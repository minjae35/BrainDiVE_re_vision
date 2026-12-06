"""Higher-visual-only acceleration. Inputs to the guide keep their gradients."""
import torch
from laion_pipeline.train import embedding_of


class InvalidSample(ValueError):
    """A measured candidate produced an invalid image or guidance trace."""


def higher_features(backbone, image):
    if backbone.training or backbone.hook_handlers:
        raise ValueError("A frozen eval-mode backbone with no active hooks is required")
    features = backbone.model(image).float()
    if features.shape != (len(image), 512):
        raise ValueError(f"Unexpected image features {features.shape}")
    return features


def roi_responses(readout, features, columns):
    prediction = readout.forward_higher(features, features, features, ["1"])
    return prediction.index_select(1, columns).mean(dim=1)


def generate_batch(pipe, backbone, readout, columns, seeds, device, guide_bf16=False):
    """Same SD precision and guide as serial. Copy traces to the host once per batch."""
    import numpy as np
    from laion_pipeline.guidance_seeds import initial_latents

    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct seeds")
    latents = torch.cat([initial_latents(s, torch.float16, "cpu") for s in seeds]).to(device)
    generators = [torch.Generator(device=device).manual_seed(s) for s in seeds]
    prompt = getattr(pipe, "_higher_empty_prompt", None)
    if prompt is None or prompt.device != device:
        with torch.no_grad():
            prompt = pipe._encode_prompt("", device, 1, False).detach()
            pipe._higher_empty_prompt = prompt
    steps = []
    response = None
    def objective(images):
        nonlocal response
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=guide_bf16):
            features = higher_features(backbone, images)
        response = roi_responses(readout, features, columns)
        # autograd.grad of a sum preserves each singleton's gradient scale.
        return -response.sum()

    original = pipe.cond_fn
    old_tweak = getattr(pipe, "brain_tweak", None)
    def probe(latents, timestep, index, text_embeddings, noise_pred_original, clip_guidance_scale):
        result, new_latents = original(latents, timestep, index, text_embeddings,
                                      noise_pred_original, clip_guidance_scale)
        if index != len(steps):
            raise RuntimeError("Scheduler step order changed")
        delta = (result.detach() - noise_pred_original.detach()).float().flatten(1)
        steps.append(torch.stack([response.detach(), delta.norm(dim=1)], dim=1))
        return result, new_latents
    pipe.cond_fn = probe
    pipe.brain_tweak = objective
    try:
        output = pipe(prompt_embeds=prompt.expand(len(seeds), -1, -1), sag_scale=.75, guidance_scale=0.,
                      num_inference_steps=50, generator=generators, latents=latents,
                      clip_guidance_scale=130, output_type="np")
    finally:
        pipe.cond_fn = original
        pipe.brain_tweak = old_tweak
    trace = torch.stack(steps).cpu().numpy().transpose(1, 0, 2)
    images = np.asarray(output.images)
    if (trace.shape != (len(seeds), 50, 2) or images.shape != (len(seeds), 512, 512, 3)
            or not np.isfinite(images).all() or not np.isfinite(trace).all() or (trace[:,:,1] <= 0).any()):
        raise InvalidSample("Invalid batch images, per-seed responses or gradients")
    return images, trace


class ResizedImages:
    """Worker-local, bounded LRU of pre-augmentation CHW float32 images for one stimulus source."""
    def __init__(self, stimuli, max_bytes):
        from collections import OrderedDict
        self.stimuli = stimuli
        self.max_bytes = max_bytes
        self.rows = OrderedDict()
        self.nbytes = 0

    def get(self, name):
        import numpy as np
        from laion_pipeline.dataset import _resized_chw
        if name in self.rows:
            self.rows.move_to_end(name)
            return self.rows[name]
        x = _resized_chw(np.asarray(self.stimuli.images.get(name, as_displayed=True)))
        if x.nbytes <= self.max_bytes:
            while self.nbytes + x.nbytes > self.max_bytes:
                self.nbytes -= self.rows.popitem(last=False)[1].nbytes
            x.setflags(write=False)
            self.rows[name] = x
            self.nbytes += x.nbytes
        return x

    def for_split(self, names):
        return [self.get(str(n)) for n in names]


class EvaluationFeatures:
    """In-memory deterministic-feature cache bound to one frozen backbone and one stimulus reader."""
    def __init__(self, backbone, stimuli, device, batch_size=64, resized=None):
        self.resized = resized
        self.backbone = backbone
        self.stimuli = stimuli
        self.device = device
        self.batch_size = batch_size
        self.rows = {}

    @torch.no_grad()
    def get(self, names):
        import numpy as np
        from laion_pipeline.dataset import CLIP_MEAN, CLIP_STD, clip_normalize

        missing = list(dict.fromkeys(n for n in names if n not in self.rows))
        for start in range(0, len(missing), self.batch_size):
            chunk = missing[start:start+self.batch_size]
            if self.resized is None:
                x = np.stack([clip_normalize(np.asarray(self.stimuli.images.get(n, as_displayed=True))) for n in chunk])
            else:
                x = np.stack([(self.resized.get(n) * (1.0/255.0) - CLIP_MEAN) / CLIP_STD for n in chunk])
            with torch.autocast(self.device.type, enabled=self.device.type=="cuda"):
                z = higher_features(self.backbone, torch.from_numpy(x).to(self.device)).cpu()
            if not torch.isfinite(z).all():
                raise ValueError("Nonfinite feature")
            self.rows.update(zip(chunk, z.unbind(0)))
        return torch.stack([self.rows[n] for n in names])


def fit_epoch(head, backbone, loader, optimizer, device, optimized=True):
    """Training-only step; optimizer, epoch/LR schedule and inner split belong to caller."""
    from laion_pipeline.train import shuffle_shift
    head.train()
    count = 0
    total = torch.zeros((), device=device, dtype=torch.float64)
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        beta = batch["beta"].to(device, non_blocking=True)
        image = shuffle_shift(image) + torch.randn_like(image) * .05
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad(), torch.autocast(device.type, enabled=device.type=="cuda"):
            z = higher_features(backbone, image) if optimized else embedding_of(backbone, image)
        predicted = head.forward_higher(z, z, z, ["1"])
        if "valid_voxels" in batch:
            valid = batch["valid_voxels"].to(device, non_blocking=True)
            # The builder rejects empty rows; equal weight per training image.
            loss = ((predicted - beta).square().masked_fill(~valid, 0).sum(1) / valid.sum(1)).mean()
        else:
            loss = torch.nn.functional.mse_loss(predicted, beta)
        loss.backward()
        optimizer.step()
        total += loss.detach().double() * len(image)
        count += len(image)
    if not count or not torch.isfinite(total):
        raise ValueError("Empty FIT or nonfinite training loss")
    return float(total / count)
