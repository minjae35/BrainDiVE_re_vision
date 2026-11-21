"""Content pins and record formats for the frozen Table 1 experiment."""

import hashlib


SOURCE_MANIFEST_SHA256 = "5b74dfd4294be99cf159e640bd7a163c5a4ff6446b7cf99f0af8bbe0807e0bd7"
PROTOCOL_SHA256 = "4e0e6b976873f4cad9d618d0195730165a5e70f33b2fdc9c1064fce955e57d77"
ARCHIVED_PROTOCOL = "81613d2b02d1ccedd9c7683a471438d4f1e312ba"
ARCHIVED_WORKER = "d66211220fa0f105bd75e1c2d06da6fb92b6c4b6cfcc61aa14c175bc4265cbf4"


def verify_sources(project, original):
    manifest = (project / "references/generation_audit/source_inputs.sha256").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != SOURCE_MANIFEST_SHA256:
        raise ValueError("Table 1 source manifest changed")
    roots = {"project": project, "original": original}
    for line in manifest.decode().splitlines():
        digest, name = line.split("  ")
        root, path = name.split("/", 1)
        if hashlib.sha256((roots[root] / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Table 1 source changed: {name}")


def expected_identity(stored, current):
    # The historical commit is an identifier in signed-off records, never a Git lookup.
    if "protocol_commit" in stored and current.get("protocol_sha256") == PROTOCOL_SHA256:
        archived = dict(current, protocol_commit=ARCHIVED_PROTOCOL, worker_sha256=ARCHIVED_WORKER)
        del archived["protocol_sha256"]
        return archived
    return current
