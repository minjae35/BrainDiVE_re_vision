# Verifying Table 1 inputs and completion records

## Source checks

On the study host, make the archived `runs/` available at the checkout root. A symlink works. Use the original `/workspace` paths and offline model cache.

Run the CPU preflight to verify the protocol, inputs, worker, and two upstream BrainDiVE source files. These checks use exact file bytes. [Source hash manifest](source_inputs.sha256)

```sh
HF_HUB_OFFLINE=1 /venv/braindive/bin/python -B -m laion_pipeline.table1_generation
```

## Completion records

| Record | Protocol and worker identity |
|---|---|
| Historical attempt | `protocol_commit` and `worker_sha256`, checked without a Git lookup |
| New attempt | `protocol_sha256` and the executing worker hash |

For both formats, verify participant, target, settings, checkpoint, latent, attempt identity, completion, trace, and PNG. Reuse intact historical outputs byte for byte.
