# Table 1 source and record verification

The CPU preflight checks the bytes of the protocol, generation inputs, worker, and two upstream BrainDiVE source files against `source_inputs.sha256`. The protocol inputs were taken from the signed-off protocol revision, and the model manifest from the preflight revision. The worker entry identifies the current reader/writer. The previously frozen data, checkpoint, model, latent, and archive checks still apply.

In a main-only checkout on the study host, make the existing `runs/` archive available at the checkout root (a symlink is sufficient). The pipeline uses the study's original `/workspace` paths and offline model cache. The following command verifies the inputs and archived pilot without launching a worker.

```sh
HF_HUB_OFFLINE=1 /venv/braindive/bin/python -B -m laion_pipeline.table1_generation
```

Historical attempts carry the original `protocol_commit` and the archived worker's `worker_sha256`. The verifier checks these as a pair without resolving a Git object. New attempts carry the protocol file's `protocol_sha256` and their executing worker's SHA-256. Both formats must match the expected subject, target, settings, checkpoint and latent. Resume and evaluation also verify the attempt identity, completed record, trace and PNG. An intact historical completion is reused byte for byte.
