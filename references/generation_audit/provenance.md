# Table 1 source and record verification

The CPU preflight checks the protocol, generation inputs, worker, and two upstream BrainDiVE source files against `source_inputs.sha256`. The protocol inputs come from the signed-off revision, the model manifest from preflight, and the worker entry from the current reader/writer. The frozen data, checkpoint, model, latent, and archive checks also apply.

In a main-only checkout on the study host, make the existing `runs/` archive available at the checkout root (a symlink is sufficient). The pipeline uses the study's original `/workspace` paths and offline model cache. The following command verifies the inputs and archived pilot without launching a worker.

```sh
HF_HUB_OFFLINE=1 /venv/braindive/bin/python -B -m laion_pipeline.table1_generation
```

Historical attempts record the original `protocol_commit` and archived `worker_sha256`. The verifier checks this pair directly without a Git lookup. New attempts record `protocol_sha256` and the executing worker's SHA-256. Both formats require the expected participant, target, settings, checkpoint, and latent. Resume and evaluation also verify the attempt identity, completion record, trace, and PNG. The verifier reuses intact historical completions byte for byte.
