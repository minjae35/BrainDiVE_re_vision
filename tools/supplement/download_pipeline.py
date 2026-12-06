"""One S3 receiver and one Engram publisher with a one-file private lookahead."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import copy_context
import http.client
import json
import math
import os
from pathlib import Path
import statistics
import sys
import threading
import time

import download as d
import download_fast as fast
import network_recovery as net


WINDOW = 3
CHOICES = ("auto", "auto8", "4", "8", "16")


class Trials:
    """Time cold-to-drained groups of real GLMsingle files under a single global cap."""

    def __init__(self, mode):
        self.counts = (4, 8) if mode == "auto8" else (4, 8, 16)
        self.sequence = (
            self.counts + self.counts[::-1] if mode.startswith("auto") else ()
        )
        self.workers = self.sequence[0] if self.sequence else int(mode)
        self.dirname = f".pipeline-trials-v1-{max(self.counts)}"
        self.records = []
        self.index = {}
        self.goal = len(self.sequence)
        self.started = None
        self.paths = []
        self.clean = True
        self.paused = False

    def plan(self, work, rows, credit):
        eligible = [
            r for r in rows if r["group"] == "GLM_audit" and int(r["bytes"]) >= fast.GIB
        ]
        seen = set()
        if self.sequence:
            by_path = {r["relative_path"]: int(r["bytes"]) for r in eligible}
            with d.directory(work, self.dirname, True) as fd:
                names = [f"{i}.json" for i in range(len(self.sequence))]
                d.recover_temps(fd, names)
                entries = set(os.listdir(fd))
                for i, name in enumerate(names):
                    if name not in entries:
                        d.require(
                            not entries.intersection(names[i + 1 :]),
                            "Gap in pipeline trial history",
                        )
                        break
                    rec = json.loads(d.small_file(fd, name))
                    paths = rec["paths"]
                    d.require(
                        rec["plan"] == d.PIN
                        and rec["connections"] == self.sequence[i]
                        and len(paths) == len(set(paths)) == WINDOW
                        and all(p in by_path and p not in seen for p in paths)
                        and sum(by_path[p] for p in paths) == rec["bytes"]
                        and math.isfinite(rec["seconds"])
                        and rec["seconds"] > 0,
                        "Invalid pipeline trial record",
                    )
                    self.records.append(rec)
                    seen.update(paths)
        cold = [
            r
            for r in eligible
            if not credit.get(r["relative_path"]) and r["relative_path"] not in seen
        ]
        if self.sequence:
            possible = len(self.records) + len(cold) // WINDOW
            if possible < len(self.sequence) and possible >= len(self.counts):
                # One complete sweep or the verified records already saved.
                self.goal = max(len(self.records), len(self.counts))
            if possible < len(self.counts):
                print(
                    f"Only {possible} comparable windows available; a full comparison may be unavailable.",
                    flush=True,
                )
            self.choose()
        self.index = {
            r["relative_path"]: i
            for i, r in enumerate(cold[: len(cold) // WINDOW * WINDOW])
        }
        keys = {r["relative_path"] for r in cold}
        # Move sidecars out of the large-file stream. The canonical manifest uses plan order.
        warm = [r for r in rows if credit.get(r["relative_path"])]
        rest = [
            r
            for r in rows
            if not credit.get(r["relative_path"]) and r["relative_path"] not in keys
        ]
        # Collect small-object latency samples before the long HDF5 stream.
        first_small = [r for r in rest if int(r["bytes"]) <= d.CHUNK][:3]
        initial_keys = {r["relative_path"] for r in first_small}
        return (
            warm
            + first_small
            + cold
            + [r for r in rest if r["relative_path"] not in initial_keys]
        )

    def choose(self):
        if not self.sequence:
            return
        if len(self.records) < self.goal:
            self.workers = self.sequence[len(self.records)]
            return
        cost = {
            n: statistics.median(
                r["seconds"] * fast.GIB / r["bytes"]
                for r in self.records
                if r["connections"] == n
            )
            for n in self.counts
        }
        self.workers = min(n for n in cost if cost[n] <= 1.05 * min(cost.values()))
        print(
            f"Pipeline auto selected {self.workers} connections | median verified MiB/s "
            + ", ".join(f"{n}={fast.GIB/2**20/v:.2f}" for n, v in cost.items()),
            flush=True,
        )

    def testing(self):
        return not self.paused and len(self.records) < self.goal

    def boundary(self, path):
        return self.testing() and path in self.index and self.index[path] % WINDOW == 0

    def begin(self, path):
        if self.boundary(path):
            print(
                f"Timing {WINDOW} fresh GLMsingle files with {self.workers} connections",
                flush=True,
            )
            self.started = time.monotonic()
            self.paths = []
            self.size = 0
            self.clean = True

    def finish(self, work, row, new):
        if self.started is None:
            return
        size = int(row["bytes"])
        self.paths.append(row["relative_path"])
        self.size += size
        self.clean &= new == size
        if len(self.paths) < WINDOW:
            return
        seconds = time.monotonic() - self.started
        self.started = None
        if not self.clean:
            print("Pipeline trial skipped (cached or reused input)", flush=True)
            return
        rec = dict(
            plan=d.PIN,
            connections=self.workers,
            paths=self.paths,
            bytes=self.size,
            seconds=seconds,
        )
        with d.directory(work, self.dirname) as fd:
            d.save_private(fd, f"{len(self.records)}.json", json.dumps(rec).encode())
        self.records.append(rec)
        print(
            f"Pipeline trial {len(self.records)}/{self.goal} | connections={self.workers} | "
            f"{WINDOW} verified files in {seconds:.2f}s | {self.size/2**20/seconds:.2f} MiB/s",
            flush=True,
        )
        self.choose()


class Receive:
    """Metrics for one receiver. Both file slots share one socket pool and progress lock."""

    def __init__(self, meter, path):
        self.meter = meter
        self.path = path
        self.new = self.wire = 0
        self.start = self.end = None
        self.stop = threading.Event()

    def elapsed(self, now):
        return (
            0
            if self.start is None
            else (self.end if self.end is not None else now) - self.start
        )

    def received_block(self, offset, length):
        with self.meter.lock:
            self.wire += length
            self.meter.received_block(offset, length)

    def finish_attempt(self, offset, durable):
        with self.meter.lock:
            if durable:
                self.new += self.meter.inflight.get(offset, 0)
            self.meter.finish_attempt(offset, durable)

    def show(self, phase):
        self.meter.show(phase)


class PipelineMeter(fast.Meter):
    def __init__(self, rows, timings, credit):
        super().__init__(rows, timings, credit)
        self.jobs = {}
        self.waiting = None
        self.waited = 0
        self.file_wire = 0

    def estimate(self, now, inflight):
        local = max(
            0,
            now
            - self.row_started
            - self.waited
            - (now - self.waiting if self.waiting is not None else 0),
        )
        received = {path: job.new for path, job in self.jobs.items()}
        job = next(reversed(self.jobs.values()), None)
        return self.eta.estimate(
            job.new + inflight if job else 0,
            job.elapsed(now) if job else 0,
            local,
            network_path=job.path if job else None,
            received=received,
        )

    def report_timings(self, rel):
        if self.timings:
            fields = " | ".join(f"{k} {v:.3f}s" for k, v in self.seconds.items())
            print(
                f"Timing {rel} | received {self.file_wire} bytes | {fields}", flush=True
            )
        self.seconds.clear()


def exists_at(base, rel, private, gid=None):
    path = Path(rel)
    try:
        with d.directory(
            base,
            str(path.parent) if path.parent != Path(".") else "",
            private=private,
            group_gid=gid,
        ) as parent:
            return d.entry(parent, path.name) is not None
    except FileNotFoundError:
        return False


class Pipeline:
    def __init__(self, mode):
        d.require(mode in CHOICES, "Unsupported pipeline connection setting")
        self.credit = {}
        self.trials = Trials(mode)
        self.recovery = net.Recovery()
        self.future = self.ahead = None

    @property
    def workers(self):
        return self.trials.workers

    def __enter__(self):
        capacity = max(self.trials.counts) if self.trials.sequence else self.workers
        self.transport = fast.Transport(capacity)
        return self

    def __exit__(self, *args):
        self.transport.close()

    @contextmanager
    def schedule(self, work, root, shared, rows, group_gid):
        self.work, self.root, self.shared, self.gid = work, root, shared, group_gid
        ordered = self.trials.plan(work, rows, self.credit)
        print(
            f"Pipeline starting with {self.workers} connections | one-file lookahead",
            flush=True,
        )
        self.following = {a["relative_path"]: b for a, b in zip(ordered, ordered[1:])}
        with ThreadPoolExecutor(max_workers=1) as self.receiver:
            try:
                yield ordered
            finally:
                if self.future is not None:
                    self.ahead.stop.set()
                    self.future.cancel()
                # The executor joins before the guard, shared descriptors and writer lock exit.

    def progress(self, rows, timings):
        self.meter = PipelineMeter(rows, timings, self.credit)
        return self.meter

    def begin_file(self, row):
        meter = self.meter
        path = row["relative_path"]
        with meter.lock:
            meter.eta.path = path
            meter.eta.copying = False
            meter.eta.workers = self.recovery.capacity(self.workers)
            meter.row_started = time.monotonic()
            meter.waited = 0
        self.trials.begin(path)
        if self.future is not None:
            d.require(self.ahead.path == path, "Unexpected prefetch order")
            with self.waiting():
                self.future.result()
            self.future = self.ahead = None

    @contextmanager
    def waiting(self):
        m = self.meter
        with m.lock:
            m.waiting = time.monotonic()
        try:
            yield
        finally:
            with m.lock:
                m.waited += time.monotonic() - m.waiting
                m.waiting = None

    def new_job(self, row):
        path = row["relative_path"]
        with self.meter.lock:
            d.require(path not in self.meter.jobs, "Duplicate range receiver")
            job = self.meter.jobs[path] = Receive(self.meter, path)
        return job

    def prepare(self, row, job):
        path = Path(job.path)
        job.start = time.monotonic()
        try:
            with d.stage_parent(self.work, path, True) as stage, d.directory(
                stage, ".ranges-" + path.name, True
            ) as cache:
                cached, missing = fast.cached_ranges(cache, d.ranges(row))
                with self.meter.lock:
                    self.meter.available += cached - self.credit.get(job.path, 0)
                    self.credit[job.path] = cached
                d.checked_space(cache, int(row["bytes"]) - cached)
                if job.stop.is_set():
                    raise InterruptedError("Prefetch cancelled")
                if "-" in row["etag"]:
                    self.recovery.run(lambda: d.confirm_parts(row, opener=self.transport.open),
                                      row["s3_uri"], "HEAD partNumber=1", self.workers, job.stop)
                if missing:
                    fast.fetch_ranges(
                        cache,
                        row,
                        missing,
                        job,
                        self.workers,
                        self.transport.open,
                        self.recovery,
                        stop=job.stop,
                    )
        finally:
            job.end = time.monotonic()

    def prefetch_next(self, row):
        after = self.following.get(row["relative_path"])
        if not after:
            return
        path = after["relative_path"]
        if self.trials.boundary(path) or (
            self.trials.started is not None and len(self.trials.paths) == WINDOW - 1
        ):
            return
        if (
            self.credit.get(path, 0) >= int(after["bytes"])
            or exists_at(self.root, path, True, self.gid)
            or exists_at(self.shared, d.shared_key(after), False)
            or exists_at(self.work, path, True)
        ):
            return
        self.ahead = self.new_job(after)
        self.future = self.receiver.submit(
            copy_context().run, self.prepare, after, self.ahead
        )

    def acquire(self, work, stage, root, row, meter, group_gid):
        path = row["relative_path"]
        with meter.lock:
            meter.eta.copying = True
        if path not in meter.jobs:
            job = self.new_job(row)
            with self.waiting():
                self.prepare(row, job)
        # This is the only handoff: data in a prepared cache is still unverified.
        self.prefetch_next(row)
        with d.directory(stage, ".ranges-" + Path(path).name) as cache:
            return fast.verify_and_copy(work, stage, cache, root, row, meter, group_gid)

    def end_file(self, row, meter):
        path = row["relative_path"]
        now = time.monotonic()
        with meter.lock:
            job = meter.jobs.pop(path, None)
            new = job.new if job else 0
            fetch = job.elapsed(now) if job else 0
            local = max(0, now - meter.row_started - meter.waited)
            meter.file_wire = job.wire if job else 0
            meter.seconds.update(
                {"receiver (overlaps)": fetch, "publisher wait": meter.waited}
            )
            meter.available += int(row["bytes"]) - self.credit.get(path, 0) - new
            meter.eta.workers = self.recovery.capacity(self.workers)
            meter.eta.finish(row, new, local + fetch, fetch)
        if self.recovery.limit is not None and self.trials.testing():
            self.trials.started = None
            self.trials.paused = True
            print("Network limit reduced; pausing connection trials for this run.", flush=True)
        self.trials.finish(self.work, row, new)


if __name__ == "__main__":
    try:
        d.main(Pipeline, CHOICES, staging_slots=2)
    except KeyboardInterrupt:
        sys.exit("Stopped; completed ranges remain available.")
    except (
        OSError,
        ValueError,
        RuntimeError,
        EOFError,
        ImportError,
        http.client.HTTPException,
        d.subprocess.SubprocessError,
    ) as exc:
        sys.exit("Stopped: " + str(exc))
