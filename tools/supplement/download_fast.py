"""Parallel 32 MiB ranges for the pinned Axon supplement; one verified object at a time."""
from collections import defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext
from contextvars import copy_context
import http.client
import json
import math
import os
from pathlib import Path
import ssl
import statistics
import sys
import threading
import time
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.parse import unquote, urlsplit, urlunsplit
from urllib.request import getproxies, proxy_bypass

import download as d
import network_recovery as net

CONNECTIONS = (1, 2, 4, 8)
TRIALS = (1, 2, 4, 8, 8, 4, 2, 1)
GIB = 1024**3


class Transport:
    """One bounded HTTP/1.1 pool, with the same environment proxy selection as urllib."""

    def __init__(self, capacity=8):
        import urllib3

        self.lib = urllib3
        host = urlsplit(d.ENDPOINT).hostname
        proxy = None if proxy_bypass(host) else getproxies().get("https")
        options = dict(
            maxsize=capacity,
            block=True,
            ssl_context=ssl.create_default_context(),
            cert_reqs=ssl.CERT_REQUIRED,
        )
        if proxy:
            parts = urlsplit(proxy if "://" in proxy else "http://" + proxy)
            d.require(
                parts.scheme in ("http", "https") and parts.hostname,
                "Unsupported HTTPS proxy",
            )
            headers = {}
            if parts.username is not None:
                credentials = (
                    unquote(parts.username) + ":" + unquote(parts.password or "")
                )
                headers = urllib3.make_headers(proxy_basic_auth=credentials)
            address = urlunsplit(parts._replace(netloc=parts.netloc.rsplit("@", 1)[-1]))
            self.pool = urllib3.ProxyManager(address, proxy_headers=headers, **options)
        else:
            self.pool = urllib3.PoolManager(**options)

    @contextmanager
    def open(self, req, timeout):
        url = req.full_url
        d.require(url.startswith(d.ENDPOINT), "Unexpected S3 origin")
        method = req.get_method()
        with net.network_io(method + "-headers/connect", self.lib.exceptions):
            resp = self.pool.request(
                method, url, headers=dict(req.header_items()), preload_content=False,
                decode_content=False, redirect=False, retries=False, timeout=timeout,
                enforce_content_length=True,
            )

        def read(*args):
            with net.network_io(method + "-body", self.lib.exceptions):
                return resp.read(*args)

        try:
            if resp.status in net.RETRY_STATUS:
                raise net.NetworkFailure(method + "-headers", f"HTTP {resp.status}",
                                         net.retry_after_seconds(resp.headers.get("Retry-After")))
            if not 200 <= resp.status < 300:
                detail = (f"{resp.reason}: {method} {url}, Range={req.get_header('Range')}, "
                          f"If-Match={req.get_header('If-match')}")
                raise HTTPError(url, resp.status, detail, resp.headers, None)
            if method == "HEAD":
                read()
            yield SimpleNamespace(status=resp.status, headers=resp.headers,
                                  geturl=lambda: url, read=read)
        finally:
            # urllib3 discards failed connects. Close unread/failed response sockets
            # before returning their pool slot. Fully consumed responses remain reusable.
            try:
                resp.close()
            finally:
                resp.release_conn()

    def close(self):
        self.pool.clear()


class RemainingTime:
    """Estimate large work per byte and small work per file; never mix their rates."""

    def __init__(self, rows, credits):
        self.pending = {r["relative_path"]: int(r["bytes"]) for r in rows}
        self.credits = credits
        self.history = defaultdict(lambda: deque(maxlen=8))
        self.path = rows[0]["relative_path"]
        self.workers = 1
        self.copying = False

    def finish(self, row, new_bytes, seconds, fetch):
        path = row["relative_path"]
        size = self.pending.pop(path)
        large = size > d.CHUNK
        if new_bytes and (not large or new_bytes >= d.CHUNK // 4):
            units = new_bytes if large else new_bytes / size
            self.history["net", large, self.workers if large else 1].append(
                (fetch, units)
            )
        self.history["local", large, self.copying or bool(new_bytes)].append(
            (max(0, seconds - fetch), size if large else 1)
        )

    def estimate(
        self,
        current_bytes,
        fetch_elapsed,
        local_elapsed,
        *,
        network_path=None,
        received=None,
    ):
        samples = {
            key: (sum(t for t, _ in vals), sum(n for _, n in vals))
            for key, vals in self.history.items()
        }
        network_path = network_path or self.path
        size = self.pending.get(network_path, 0)
        large = size > d.CHUNK
        if (
            size
            and current_bytes > 0
            and fetch_elapsed > 0
            and (not large or current_bytes >= d.CHUNK // 4)
        ):
            key = ("net", large, self.workers if large else 1)
            seconds, units = samples.get(key, (0, 0))
            samples[key] = (
                seconds + fetch_elapsed,
                units + (current_bytes if large else current_bytes / size),
            )
        # During a concurrency transition, use the same size class until the new
        # setting has a representative observation of its own.
        net_rates = {}
        for big in (False, True):
            vals = [
                v
                for (phase, category, _), v in samples.items()
                if phase == "net" and category == big
            ]
            if vals:
                sec, units = samples.get(
                    ("net", big, self.workers if big else 1),
                    (sum(t for t, _ in vals), sum(n for _, n in vals)),
                )
                net_rates[big] = sec / units
        net = local = 0.0
        receive_end = verify_end = previous_verify_end = 0.0
        unknown = set()
        for path, size in self.pending.items():
            active = path == self.path
            received_here = (received or {}).get(path, 0)
            if path == network_path:
                received_here = current_bytes
            missing = max(0, size - self.credits.get(path, 0) - received_here)
            fetch_seconds = local_seconds = 0.0
            big = size > d.CHUNK
            category = "large" if big else "small"
            if missing:
                if big in net_rates:
                    fetch_seconds = net_rates[big] * (
                        missing if big else missing / size
                    )
                    net += fetch_seconds
                else:
                    unknown.add(category + " receive")
            copying = self.credits.get(path, 0) < size or (active and self.copying)
            key = ("local", big, copying)
            if key in samples:
                sec, units = samples[key]
                predicted = sec / units * (size if big else 1)
                local_seconds = max(0, predicted - (local_elapsed if active else 0))
                local += local_seconds
            else:
                unknown.add(category + (" copy/verify" if copying else " recheck"))
            # Two file slots: fetch i can overlap verification i-1 only.
            receive_end = max(receive_end, previous_verify_end) + fetch_seconds
            previous_verify_end, verify_end = (
                verify_end,
                max(verify_end, receive_end) + local_seconds,
            )
        modeled = net + local if received is None else verify_end
        if unknown:
            return f"calibrating ({modeled:.0f}s modeled; awaiting {', '.join(sorted(unknown))})"
        if received is not None:
            return f"{modeled:.0f}s (overlapped receive/verify estimate)"
        return f"{net+local:.0f}s (receive {net:.0f}s + local {local:.0f}s)"


class Meter(d.Progress):
    """Workers report bytes. Only the coordinating thread enters timed phases."""

    def __init__(self, rows, timings, credits):
        super().__init__(rows, timings)
        self.lock = threading.RLock()
        self.available = sum(credits.values())
        self.inflight = {}
        self.new_bytes = 0
        self.fetch_started = None
        self.eta = RemainingTime(rows, credits)
        self.file_base = 0
        self.row_started = self.started
        self.row_fetch = 0.0

    def received_block(self, offset, length):
        with self.lock:
            self.wire += length
            self.inflight[offset] = self.inflight.get(offset, 0) + length

    def finish_attempt(self, offset, durable):
        with self.lock:
            n = self.inflight.pop(offset, 0)
            if durable:
                self.available += n
                self.new_bytes += n

    @contextmanager
    def receiving(self):
        start = time.monotonic()
        self.fetch_started = start
        try:
            with self.phase("range fetch"):
                yield
        finally:
            elapsed = time.monotonic() - start
            self.row_fetch = elapsed
            self.fetch_started = None

    def phase(self, name):
        if name == "Engram copy":
            self.eta.copying = True
        return super().phase(name)

    def estimate(self, now, inflight):
        fetch_elapsed = now - self.fetch_started if self.fetch_started is not None else self.row_fetch
        return self.eta.estimate(
            self.new_bytes - self.file_base + inflight, fetch_elapsed,
            max(0, now - self.row_started - fetch_elapsed)
        )

    def show(self, phase, force=False):
        with self.lock:
            now = time.monotonic()
            if not force and now - self.last < 5:
                return
            self.last = now
            inflight = sum(self.inflight.values())
            available = self.available + inflight
            eta = self.estimate(now, inflight)
            if not self.eta.pending and phase != "manifest verified":
                eta = "finalizing manifest"
            elapsed = max(0.001, now - self.started)
            pct = min(
                100 if phase == "manifest verified" else 99.999,
                100 * self.done / self.total,
            )
            print(
                f"{100*available/self.total:.3f}% received/available | {pct:.3f}% verified | "
                f"{self.files}/{self.count} files | inflight {inflight:,} B | "
                f"wire avg {self.wire/elapsed/2**20:.2f} MiB/s | elapsed {elapsed:.0f}s | "
                f"ETA {eta} | {phase}",
                flush=True,
            )

    def report_timings(self, rel):
        if self.timings:
            fields = " | ".join(
                f"{key} {value:.3f}s" for key, value in self.seconds.items()
            )
            print(
                f"Timing {rel} | received {self.wire-self.previous_wire} bytes | {fields}",
                flush=True,
            )
        self.previous_wire = self.wire
        self.seconds.clear()


class Attempt:
    def __init__(self, meter, offset, stop):
        self.meter = meter
        self.offset = offset
        self.stop = stop

    def phase(self, name):
        return nullcontext()

    def received(self, length):
        self.meter.received_block(self.offset, length)
        if self.stop.is_set():
            raise InterruptedError("Range transfer cancelled")

    def show(self, phase):
        self.meter.show(phase)


def range_blocks(cache, row, identities):
    """Both the verification pass and copy pass traverse exactly the same private inodes."""
    for name, size in d.ranges(row).items():
        with d.file_read(cache, name) as f:
            st = os.fstat(f.fileno())
            d.require(
                d.stamp(st) == identities[name]
                and st.st_nlink == 1
                and st.st_size == size,
                "Cached range changed: " + name,
            )
            while True:
                block = f.read(d.PART)
                if not block:
                    break
                yield block
            d.require(
                d.stamp(d.owned_entry(cache, name)) == identities[name],
                "Cached range changed during read: " + name,
            )


def fetch_ranges(cache, row, missing, meter, workers, opener, recovery, stop=None):
    stop = stop or threading.Event()
    remaining = iter(missing)

    def fetch_one(name):
        start = int(name)
        length = min(d.CHUNK, int(row["bytes"]) - start)
        progress = Attempt(meter, start, stop)

        def attempt():
            if stop.is_set():
                raise InterruptedError("Range transfer cancelled")
            durable = False
            try:
                d.checked_space(cache, length)
                with d.fresh(cache) as (tmp, out):
                    d.request(
                        row,
                        start,
                        start + length - 1,
                        progress,
                        out,
                        opener=opener,
                    )
                    d.publish(cache, tmp, out, name)
                durable = True
            finally:
                meter.finish_attempt(start, durable)

        recovery.run(attempt, row["s3_uri"], f"{start}-{start + length - 1}", workers, stop)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = set()
        try:
            while True:
                while len(pending) < workers:
                    name = next(remaining, None)
                    if name is None:
                        break
                    pending.add(pool.submit(copy_context().run, fetch_one, name))
                if not pending:
                    break
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for task in done:
                    task.result()
        finally:
            stop.set()
            for future in pending:
                future.cancel()


def cached_ranges(cache, expected):
    d.recover_temps(cache, expected)
    existing = set(os.listdir(cache))
    d.require(existing <= expected.keys(), "Unexpected cached range name")
    for name in existing:
        st = d.owned_entry(cache, name)
        d.require(
            st.st_nlink == 1 and st.st_size == expected[name],
            "Invalid cached range " + name,
        )
    cached = sum(expected[n] for n in existing)
    return cached, [name for name in expected if name not in existing]


def verify_and_copy(work, stage, cache, root, row, meter, group_gid):
    path = Path(row["relative_path"])
    identities = {}
    for name, length in d.ranges(row).items():
        st = d.owned_entry(cache, name)
        d.require(st.st_nlink == 1 and st.st_size == length, "Invalid completed range")
        identities[name] = d.stamp(st)
    hashes = d.Hashes(row)
    with meter.phase("staging verify"):
        for block in range_blocks(cache, row, identities):
            hashes.add(block)
            meter.show("verifying cached ranges " + path.name)
        digest = hashes.finish()
    return d.copy_verified(
        work,
        stage,
        path.name,
        root,
        row,
        digest,
        meter,
        group_gid,
        blocks=range_blocks(cache, row, identities),
    )


class Transfer:
    def __init__(self, connections):
        self.auto = connections == "auto"
        self.workers = 4 if self.auto else int(connections)
        d.require(self.workers in CONNECTIONS, "Unsupported connection count")
        self.credit = {}
        self.transport = None
        self.recovery = net.Recovery()
        self.samples = []
        self.trial_count = len(TRIALS)
        self.sample = False
        self.loaded = False

    def __enter__(self):
        self.transport = Transport()
        return self

    def __exit__(self, *args):
        self.transport.close()

    def progress(self, rows, timings):
        self.rows = {r["relative_path"]: r for r in rows}
        self.meter = Meter(rows, timings, self.credit)
        return self.meter

    def begin_file(self, row):
        self.sample = False
        self.row_started = self.meter.row_started = time.monotonic()
        self.meter.row_fetch = 0
        self.before = self.meter.file_base = self.meter.new_bytes
        self.meter.eta.path = row["relative_path"]
        self.meter.eta.copying = False

    def end_file(self, row, meter):
        size = int(row["bytes"])
        new = meter.new_bytes - self.before
        meter.available += size - self.credit.get(row["relative_path"], 0) - new
        elapsed = time.monotonic() - self.row_started
        meter.eta.workers = self.recovery.capacity(self.workers)
        meter.eta.finish(row, new, elapsed, meter.row_fetch)
        meter.row_started = time.monotonic()
        meter.row_fetch = 0
        if self.sample and self.recovery.limit is None:
            with d.directory(self.work, ".connection-trials-v1") as fd:
                rec = dict(
                    plan=d.PIN,
                    path=row["relative_path"],
                    connections=self.workers,
                    size=size,
                    seconds=elapsed,
                )
                d.save_private(
                    fd, f"{len(self.samples)}.json", json.dumps(rec).encode()
                )
                self.samples.append(rec)
                print(
                    f"Trial {len(self.samples)}/{self.trial_count} | connections={self.workers} | "
                    f"verified file {elapsed:.2f}s ({size/2**20/elapsed:.2f} MiB/s) | "
                    f"{row['relative_path']}",
                    flush=True,
                )
                if len(self.samples) == self.trial_count:
                    self.select()

    def select(self):
        costs = {
            n: statistics.median(
                r["seconds"] * GIB / r["size"]
                for r in self.samples
                if r["connections"] == n
            )
            for n in CONNECTIONS
        }
        self.workers = min(n for n in costs if costs[n] <= 1.05 * min(costs.values()))
        print(
            f"Auto selected {self.workers} connections | median verified seconds/GiB: "
            + ", ".join(f"{n}={v:.2f}" for n, v in costs.items()),
            flush=True,
        )

    def trial(self, work, row, fresh):
        if not self.auto or self.recovery.limit is not None:
            return
        self.work = work
        if not self.loaded:
            with d.directory(work, ".connection-trials-v1", True) as fd:
                names = [f"{i}.json" for i in range(len(TRIALS))]
                d.recover_temps(fd, names)
                seen = set()
                for i, name in enumerate(names):
                    data = d.small_file(fd, name)
                    if data is None:
                        d.require(
                            not set(os.listdir(fd)).intersection(names[i + 1 :]),
                            "Incomplete trial history",
                        )
                        break
                    r = json.loads(data)
                    src = self.rows.get(r["path"])
                    d.require(
                        src
                        and src["group"] == "GLM_audit"
                        and r["path"] not in seen
                        and r["plan"] == d.PIN
                        and r["connections"] == TRIALS[i]
                        and r["size"] == int(src["bytes"]) >= GIB
                        and math.isfinite(r["seconds"])
                        and r["seconds"] > 0,
                        "Invalid connection trial",
                    )
                    self.samples.append(r)
                    seen.add(r["path"])
                candidates = sum(
                    r["group"] == "GLM_audit"
                    and int(r["bytes"]) >= GIB
                    and not self.credit.get(key)
                    and key not in seen
                    for key, r in self.rows.items()
                )
                if len(self.samples) + candidates < len(TRIALS):
                    self.trial_count = len(CONNECTIONS)
                if len(self.samples) >= self.trial_count:
                    self.select()
                elif len(self.samples) + candidates < len(CONNECTIONS):
                    print(
                        "Fewer than four unused large GLMsingle files remain; "
                        "a complete comparison may be unavailable.",
                        flush=True,
                    )
            self.loaded = True
        if len(self.samples) < self.trial_count:
            self.sample = (
                fresh
                and row["group"] == "GLM_audit"
                and int(row["bytes"]) >= GIB
                and all(r["path"] != row["relative_path"] for r in self.samples)
            )
            self.workers = TRIALS[len(self.samples)] if self.sample else 4

    def acquire(self, work, stage, root, row, meter, group_gid):
        path = Path(row["relative_path"])
        expected = d.ranges(row)
        with d.directory(stage, ".ranges-" + path.name, True) as cache:
            cached, missing = cached_ranges(cache, expected)
            meter.available += cached - self.credit.get(str(path), 0)
            self.credit[str(path)] = cached
            self.trial(work, row, not cached)
            meter.eta.workers = self.recovery.capacity(self.workers)
            meter.eta.copying = True
            with meter.phase("S3 metadata"):
                if "-" in row["etag"]:
                    self.recovery.run(lambda: d.confirm_parts(row, opener=self.transport.open),
                                      row["s3_uri"], "HEAD partNumber=1", self.workers)
            if missing:
                d.checked_space(cache, int(row["bytes"]) - cached)
                with meter.receiving():
                    fetch_ranges(cache, row, missing, meter, self.workers, self.transport.open, self.recovery)
            return verify_and_copy(work, stage, cache, root, row, meter, group_gid)


if __name__ == "__main__":
    try:
        d.main(Transfer)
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
