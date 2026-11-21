# Verifying Table 1 inputs and completion records

The CPU preflight checks the protocol, inputs, worker, and two upstream BrainDiVE sources against [source_inputs.sha256](source_inputs.sha256). On the study host, make the archived `runs/` available at the checkout root (a symlink suffices) and retain the original `/workspace` paths and offline model cache.

```sh
HF_HUB_OFFLINE=1 /venv/braindive/bin/python -B -m laion_pipeline.table1_generation
```

Historical attempts use `protocol_commit` and `worker_sha256` without a Git lookup. New attempts use `protocol_sha256` and the executing worker hash. Both verify participant, target, settings, checkpoint, latent, attempt identity, completion, trace, and PNG. Intact historical outputs are reused byte for byte.
