"""Import checks with files actually resolved in the offline GPU runtime."""
import importlib
from importlib.metadata import PackageNotFoundError, requires, version
from packaging.requirements import Requirement
import json
import sys
import torch

from laion_pipeline.guidance import load_original_pipeline_class
from diffusers import DPMSolverMultistepScheduler
from transformers import CLIPTextModel, CLIPTokenizer
import timm
from safetensors.torch import load_file
from huggingface_hub import constants

def main():
    if sys.version_info < (3,11) or not constants.HF_HUB_OFFLINE or not torch.version.cuda:
        raise RuntimeError('Requires Python 3.11+, CUDA-enabled PyTorch and offline HF resolution')
    modules=['torch','torchvision','diffusers','accelerate','transformers','timm','safetensors','tokenizers','huggingface_hub']
    loaded={name: dict(version=version(name),file=importlib.import_module(name).__file__) for name in modules}
    # Check the private wheel set against the packages that actually supply its dependencies.
    # PyTorch and torchvision use the existing Axon CUDA builds.
    for module in ('diffusers','accelerate','transformers','timm','safetensors','tokenizers','huggingface_hub','fsspec'):
        for entry in requires(module) or []:
            dep=Requirement(entry)
            if dep.marker and not dep.marker.evaluate({'extra':''}):
                continue
            try:
                actual=version(dep.name)
            except PackageNotFoundError as exc:
                raise RuntimeError(f'{module} needs {entry}') from exc
            if dep.specifier and not dep.specifier.contains(actual,prereleases=True):
                raise RuntimeError(f'{module} needs {entry}, found {actual}')
    if timm.__version__!='1.0.31' or load_original_pipeline_class().__name__!='mypipelineSAG':
        raise ValueError('Pinned backbone or original SAG import failed')
    if not timm.is_model('vit_base_patch16_clip_224.laion2b'):
        raise ValueError('CLIP ViT-B/16 variant unavailable')
    print(json.dumps(dict(python=sys.executable,modules=loaded,cuda_build=torch.version.cuda),indent=2))
if __name__=='__main__':
    main()
