"""Selectively acquire the pinned LAION-fMRI supplement. Python 3 standard library."""
import argparse
import csv
import fcntl
import hashlib
import http.client
import io
import json
import os
import grp
import pwd
import re
from contextvars import ContextVar
import stat
import subprocess
import secrets
from contextlib import contextmanager, nullcontext
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

# Also support the documented direct script invocation outside the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from braindive_site import path as site_path, settings

NFS = settings.get("nfs", {})
if not NFS:
    raise ValueError("For private storage use research/portable_data.py fetch")

ROOT = site_path("supplement")
SHARED = site_path("shared")
PLAN = Path(__file__).resolve().with_name("targets.2026-12-05T1549Z.tsv")
PIN = "d9d51700417b5a5634438ac2e70d9075751420a97c0467c980c8dbd93bf24b36"
TOTAL = 149067259553
WORK = site_path("staging")
PART = 8 * 1024**2
RESERVE = 1024**3
ENDPOINT = "https://laion-fmri.s3.us-west-2.amazonaws.com/"


EXPECTED_CONTENT = {}


def load_plan():
    data = PLAN.read_bytes()
    if hashlib.sha256(data).hexdigest() != PIN:
        raise ValueError(f"{PLAN.name} differs from the audited plan")
    rows = list(csv.DictReader(io.StringIO(data.decode()), delimiter="\t"))
    if len(rows) != 808 or sum(int(r["bytes"]) for r in rows) != TOTAL:
        raise ValueError("Unexpected inventory")
    from research.portable_data import records
    content = {(r['s3_uri'], r['etag'], r['bytes']): r['sha256'] for r in records()}
    for row in rows:
        key = (row['s3_uri'], row['etag'], row['bytes'])
        EXPECTED_CONTENT[key] = content[key]
    return rows


MOUNT = Path(NFS["mount"])
SOURCE = NFS["source"]
CHUNK = 32 * 1024**2
DIR = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY
READ = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
EXTRA = ["observed_sha256", "storage", "effective_path", "etag_part_bytes"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def safe_parts(rel):
    parts = str(rel).split("/")
    require(all(p not in ("", ".", "..") for p in parts), "Unsafe relative path")
    return parts


def mount_check(writable=True):
    line = subprocess.check_output(
        [
            "findmnt",
            "-n",
            "-T",
            str(ROOT.parent.parent),
            "-o",
            "TARGET,SOURCE,FSTYPE,OPTIONS",
        ],
        universal_newlines=True,
    )
    target, source, fs, opts = line.strip().split()
    require(
        (target, source) == (str(MOUNT), SOURCE)
        and fs in ("nfs", "nfs4")
        and (not writable or "rw" in opts.split(","))
        and not {"nolock", "local_lock=all", "local_lock=flock"}.intersection(
            opts.split(",")
        ),
        "Expected writable Engram NFS export; observed " + line.strip(),
    )


def mount_id(fd):
    for line in Path("/proc/self/fdinfo/{}".format(fd)).read_text().splitlines():
        if line.startswith("mnt_id:"):
            return int(line.split()[1])
    raise RuntimeError("Linux mount ID unavailable")


# The fixed tool directory is outside the group-writable Engram namespace.
PIN_DIR = Path(NFS["namespace_pins"])
GUARD = ContextVar("engram_guard", default=lambda: None)


def check_axon_exception(mount, home):
    top, user = os.fstat(mount), os.fstat(home)
    uid = os.getuid()
    differences = []

    def compare(field, actual, expected):
        if actual != expected:
            differences.append(f"{field}: observed {actual!r}, expected {expected!r}")

    compare("mount path", str(MOUNT), NFS["mount"])
    compare("supplement path", str(ROOT), str(MOUNT / NFS["user"] / NFS["container"] / NFS["root_name"]))
    compare(f"caller (uid={uid})", pwd.getpwuid(uid).pw_name, NFS["user"])
    compare("export GID", top.st_gid, NFS["export_gid"])
    for label, st, owner, group in (("export", top, 0, NFS["export_group"]),
                                     ("personal", user, uid, NFS["personal_group"])):
        compare(f"{label} owner UID", st.st_uid, owner)
        compare(f"{label} mode", oct(stat.S_IMODE(st.st_mode)), "0o770")
        try:
            name = grp.getgrgid(st.st_gid).gr_name
        except KeyError:
            name = None
        actual = name
        if label == "personal" and name:
            actual = re.sub(r"[ _-]", "", name.casefold().split("\\")[-1].split("@")[0])
        compare(f"{label} group (gid={st.st_gid}, NSS={name!r})", actual, group)
    if differences:
        raise ValueError("Unrecognized writable export root: " + "; ".join(differences))


@contextmanager
def pinned_namespace(anchors, remember, action):
    # Compare each named component with its still-open descriptor. Names are
    # diagnostic anchors; all writes continue through descriptors.
    expected = [(path, fd, os.fstat(fd)) for path, fd in anchors]

    outer_guard = GUARD.get()

    def check():
        outer_guard()
        for path, fd, original in expected:
            current = os.stat(path, follow_symlinks=False)
            require(
                os.path.samestat(original, current)
                and (current.st_uid, current.st_gid, current.st_mode)
                == (original.st_uid, original.st_gid, original.st_mode)
                and os.readlink("/proc/self/fd/{}".format(fd)) == str(path),
                "Engram namespace changed: " + str(path),
            )

    check()
    if remember:
        # NFS device and mount IDs are client-local. Persist export name and
        # file IDs across jobs, plus owner/group. Never silently refresh pins.
        identity = (
            SOURCE
            + "\n"
            + "".join(
                "{} {} {} {}\n".format(path, st.st_ino, st.st_uid, st.st_gid)
                for path, _, st in expected
            )
        ).encode()
        fd = os.open(str(PIN_DIR), DIR)
        try:
            st = os.fstat(fd)
            require(
                st.st_uid == os.getuid() and not st.st_mode & 0o022,
                "Unsafe pin directory",
            )
            name = ".axon-namespace-v1"
            if entry(fd, name) is None:
                require(action == "check", "Run check first to register this namespace")
                with fresh(fd) as (tmp, out):
                    out.write(identity)
                    publish(fd, tmp, out, name)
            with file_read(fd, name) as f:
                require(
                    f.read(len(identity) + 1) == identity,
                    "Engram namespace differs from registered identity",
                )
        finally:
            os.close(fd)
    token = GUARD.set(check)
    try:
        yield
        check()
    finally:
        GUARD.reset(token)


def report_quota():
    try:
        result = subprocess.run(
            ["quota", "-w"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=8,
            universal_newlines=True,
        )
        print("User quota command output:", result.stdout.strip() or "(empty)")
    except (OSError, subprocess.TimeoutExpired) as exc:
        print("User quota query unavailable:", exc)
    print(
        "Effective available user/group/project quota is unconfirmed. Free space is filesystem-wide."
    )


@contextmanager
def directory(base, rel, create=False, private=True, group_gid=None, base_path=None):
    fd = os.dup(base)
    origin_mount = mount_id(fd)
    try:
        for name in safe_parts(rel) if rel else ():
            if create:
                GUARD.get()()
                if base_path is not None:
                    require(
                        os.readlink(f"/proc/self/fd/{fd}") == str(base_path),
                        "Destination parent moved",
                    )
                try:
                    os.mkdir(name, 0o700, dir_fd=fd)
                except FileExistsError:
                    pass
            if base_path is not None:
                base_path = base_path / name
            child = os.open(name, DIR, dir_fd=fd)
            os.close(fd)
            fd = child
            st = os.fstat(fd)
            require(mount_id(fd) == origin_mount, "Unexpected nested mount")
            if private:
                require(
                    st.st_uid == os.getuid()
                    and (
                        not st.st_mode & 0o022
                        or (
                            stat.S_IMODE(st.st_mode) == 0o770 and st.st_gid == group_gid
                        )
                    ),
                    f"Unsafe supplement directory {name!r}: uid={st.st_uid}, "
                    f"gid={st.st_gid}, mode={stat.S_IMODE(st.st_mode):04o}",
                )
        yield fd
    finally:
        os.close(fd)


@contextmanager
def supplement_tree(home, create, axon_exception):
    with directory(home, NFS["container"], create, private=False) as datasets:
        st = os.fstat(datasets)
        mode = stat.S_IMODE(st.st_mode)
        # This container holds the pinned root name, never payload or staging files.
        shared_container = (
            axon_exception and mode == 0o770 and st.st_gid == os.fstat(home).st_gid
        )
        require(
            st.st_uid == os.getuid() and (not mode & 0o022 or shared_container),
            f"Unsafe datasets container {ROOT.parent}: uid={st.st_uid}, gid={st.st_gid}, mode={mode:04o}",
        )
        gid = os.fstat(home).st_gid if axon_exception else None
        with directory(datasets, ROOT.name, create, group_gid=gid) as root:
            yield datasets, root


@contextmanager
def file_read(fd, name):
    require(len(safe_parts(name)) == 1, "Expected basename")
    with os.fdopen(os.open(name, READ, dir_fd=fd), "rb") as f:
        require(stat.S_ISREG(os.fstat(f.fileno()).st_mode), "Expected regular file")
        yield f


def stamp(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def checked_space(fd, needed):
    GUARD.get()()
    stats = os.fstatvfs(fd)
    free = stats.f_bavail * stats.f_frsize
    if free < needed + RESERVE:
        raise OSError(
            "Insufficient filesystem space: available={}, required={} + reserve".format(
                free, needed
            )
        )
    return free


def allowed_file_mode(st, group_gid):
    mode = stat.S_IMODE(st.st_mode)
    return not (mode & 0o7002) and (not (mode & 0o020) or st.st_gid == group_gid)


@contextmanager
def fresh(fd, group_gid=None):
    # No pre-existing inode is ever opened for writing, including resume state.
    name = ".tmp-" + secrets.token_hex(16)
    GUARD.get()()
    raw = os.open(
        name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=fd
    )
    with os.fdopen(raw, "wb") as f:
        st = os.fstat(raw)
        try:
            require(
                stat.S_ISREG(st.st_mode)
                and st.st_uid == os.getuid()
                and st.st_nlink == 1
                and (
                    stat.S_IMODE(st.st_mode) == 0o600
                    or (group_gid is not None and allowed_file_mode(st, group_gid))
                ),
                f"Unsafe new temporary file: uid={st.st_uid}, mode={stat.S_IMODE(st.st_mode):04o}; "
                "unexpected file owner, link count or permissions",
            )
            yield name, f
        finally:
            # Unlinking an open name on NFS can leave a .nfs alias until after close.
            GUARD.get()()
            require(os.path.samestat(os.stat(name, dir_fd=fd, follow_symlinks=False), st),
                    "Temporary name changed")
            f.close()
            GUARD.get()()
            current = os.stat(name, dir_fd=fd, follow_symlinks=False)
            require(os.path.samestat(current, st), "Temporary name changed")
            os.unlink(name, dir_fd=fd)


def publish(fd, name, f, dest):
    f.flush()
    os.fsync(f.fileno())
    st = os.stat(name, dir_fd=fd, follow_symlinks=False)
    require(
        st.st_nlink == 1 and os.path.samestat(st, os.fstat(f.fileno())),
        "Temporary file changed",
    )
    GUARD.get()()
    os.link(name, dest, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
    os.fsync(fd)


class Progress:
    def __init__(self, rows, timings=False):
        self.total = sum(int(r["bytes"]) for r in rows)
        self.count = len(rows)
        self.done = self.files = self.wire = 0
        self.started = time.monotonic()
        self.last = self.started - 10
        self.timings = timings
        self.seconds = {}
        self.active_phase = None
        self.phase_start = self.started
        self.previous_wire = 0

    @contextmanager
    def phase(self, name):
        if not self.timings:
            yield
            return
        now = time.monotonic()
        parent = self.active_phase
        if parent is not None:
            self.seconds[parent] += now - self.phase_start
        self.seconds.setdefault(name, 0.0)
        self.active_phase, self.phase_start = name, now
        try:
            yield
        finally:
            now = time.monotonic()
            self.seconds[name] += now - self.phase_start
            self.active_phase, self.phase_start = parent, now

    def received(self, size):
        self.wire += size

    def report_timings(self, rel):
        if self.timings:
            phases = " | ".join(f"{name} {self.seconds.get(name, 0):.3f}s"
                                for name in ("S3", "staging", "Engram copy", "verify"))
            wire = self.wire - self.previous_wire
            print(f"Timing {rel} | received {wire} bytes | {phases}", flush=True)
            self.previous_wire = self.wire
            self.seconds.clear()

    def show(self, phase, force=False):
        now = time.monotonic()
        if not force and now - self.last < 5:
            return
        elapsed = max(0.001, now - self.started)
        self.last = now
        eta = (
            "pending"
            if not self.done
            else "{:.0f}s".format((self.total - self.done) * elapsed / self.done)
        )
        print(
            "{:.3f}% verified | {}/{} files | wire avg {:.2f} MiB/s | elapsed {:.0f}s | estimated remaining {} | {}".format(
                100.0
                if self.files == self.count and force
                else min(99.999, self.done * 100 / self.total),
                self.files,
                self.count,
                self.wire / elapsed / 2**20,
                elapsed,
                eta,
                phase,
            ),
            flush=True,
        )


class Hashes:
    def __init__(self, row):
        self.row = row
        self.sha = hashlib.sha256()
        self.md = hashlib.md5()
        self.parts = []
        self.used = self.size = 0

    def add(self, data):
        self.sha.update(data)
        self.size += len(data)
        if "-" not in self.row["etag"]:
            self.md.update(data)
            return
        while data:
            n = min(PART - self.used, len(data))
            self.md.update(data[:n])
            self.used += n
            data = data[n:]
            if self.used == PART:
                self.parts.append(self.md.digest())
                self.md = hashlib.md5()
                self.used = 0

    def finish(self):
        if "-" in self.row["etag"]:
            parts = self.parts + ([self.md.digest()] if self.used else [])
            tag = hashlib.md5(b"".join(parts)).hexdigest() + "-" + str(len(parts))
        else:
            tag = self.md.hexdigest()
        require(
            tag == self.row["etag"] and self.size == int(self.row["bytes"]),
            "Pinned ETag or size mismatch",
        )
        sha = self.sha.hexdigest()
        require(
            not self.row["historic_sha256"] or sha == self.row["historic_sha256"],
            "Historical SHA-256 mismatch",
        )
        locked = EXPECTED_CONTENT.get((self.row.get("s3_uri"), self.row["etag"], self.row["bytes"]))
        require(locked is None or sha == locked, "Published content SHA-256 mismatch")
        return sha


def inspect(base, rel, row, progress, private, group_gid=None):
    path = Path(rel)
    safe_parts(rel)
    with progress.phase("verify"), directory(
        base, str(path.parent) if path.parent != Path(".") else "", private=private, group_gid=group_gid
    ) as parent:
        with file_read(parent, path.name) as f:
            st = os.fstat(f.fileno())
            require(
                not private
                or (
                    st.st_nlink == 1
                    and st.st_uid == os.getuid()
                    and allowed_file_mode(st, group_gid)
                ),
                "Unsafe supplement file or hard link: " + rel,
            )
            before = stamp(st)
            require(before[2] == int(row["bytes"]), "size mismatch: " + rel)
            h = Hashes(row)
            for b in iter(lambda: f.read(1024**2), b""):
                h.add(b)
                progress.show("checking " + path.name)
            require(
                before
                == stamp(os.stat(path.name, dir_fd=parent, follow_symlinks=False)),
                "File changed",
            )
            return h.finish(), before


def url(row):
    return ENDPOINT + quote(row["s3_uri"].split("/", 3)[3], safe="/")


def confirm_parts(row, opener=None):
    if "-" not in row["etag"]:
        return
    address = url(row) + "?partNumber=1"
    req = Request(address, method="HEAD", headers={"If-Match": '"' + row["etag"] + '"'})
    with (opener or urlopen)(req, timeout=60) as resp:
        count = int(row["etag"].split("-")[1])
        require(
            resp.geturl() == address
            and resp.status in (200, 206)
            and resp.headers.get("ETag") == '"' + row["etag"] + '"'
            and int(resp.headers.get("Content-Length", -1)) == PART
            and int(resp.headers.get("x-amz-mp-parts-count", -1)) == count,
            "S3 did not confirm multipart geometry for " + address,
        )


class ShortResponse(EOFError):
    """The peer ended a response before all advertised range bytes arrived."""


def request(row, start, end, progress, output, opener=None):
    size = int(row["bytes"])
    req = Request(
        url(row),
        headers={
            "Range": "bytes={}-{}".format(start, end),
            "If-Match": '"' + row["etag"] + '"',
            "Accept-Encoding": "identity",
        },
    )
    with progress.phase("S3"), (opener or urlopen)(req, timeout=60) as resp:
        require(
            resp.geturl() == url(row)
            and resp.headers.get("ETag") == '"' + row["etag"] + '"',
            "Response identity mismatch",
        )
        full = start == 0 and end == size - 1
        require(
            (
                resp.status == 206
                and resp.headers.get("Content-Range")
                == "bytes {}-{}/{}".format(start, end, size)
            )
            or (full and resp.status == 200),
            "Invalid range response",
        )
        left = end - start + 1
        require(
            int(resp.headers.get("Content-Length", -1)) == left,
            "Incorrect range length",
        )
        while left:
            b = resp.read(min(1024**2, left))
            if not b:
                raise ShortResponse("Short response")
            with progress.phase("staging"):
                output.write(b)
            left -= len(b)
            progress.received(len(b))
            progress.show("receiving " + Path(row["relative_path"]).name)


def retry(operation, cancel=None):
    for attempt in range(7):
        try:
            return operation()
        except HTTPError as exc:
            if exc.code not in (408, 429, 500, 502, 503, 504) or attempt == 6:
                raise
        except (
            URLError,
            TimeoutError,
            ConnectionError,
            EOFError,
            http.client.HTTPException,
        ):
            if attempt == 6:
                raise
        print("Transient transfer error; retry {}/6".format(attempt + 1), flush=True)
        delay = min(2**attempt, 30)
        if cancel is None:
            time.sleep(delay)
        elif cancel.wait(delay):
            raise InterruptedError("Range transfer cancelled")


def entry(fd, name):
    try:
        return os.stat(name, dir_fd=fd, follow_symlinks=False)
    except FileNotFoundError:
        return None


def owned_entry(fd, name):
    st = os.stat(name, dir_fd=fd, follow_symlinks=False)
    require(
        stat.S_ISREG(st.st_mode)
        and st.st_uid == os.getuid()
        and stat.S_IMODE(st.st_mode) == 0o600,
        "Unexpected staging file: " + name,
    )
    return st


def recover_temps(fd, destinations):
    # Called under the supplement lock, only in private managed directories.
    names = os.listdir(fd)
    temps = [n for n in names if re.fullmatch(r"\.tmp-[0-9a-f]{32}", n)]
    if not temps:
        return
    # The only recoverable double link is to a known destination in this
    # same directory. Leave unrelated links untouched.
    entries = (entry(fd, n) for n in destinations)
    paired = {
        (st.st_dev, st.st_ino) for st in entries if st and stat.S_ISREG(st.st_mode)
    }
    for n in temps:
        st = owned_entry(fd, n)
        if st.st_nlink == 1 or (st.st_nlink == 2 and (st.st_dev, st.st_ino) in paired):
            GUARD.get()()
            os.unlink(n, dir_fd=fd)


def ranges(row):
    return {
        str(i): min(CHUNK, int(row["bytes"]) - i)
        for i in range(0, int(row["bytes"]), CHUNK)
    }


def cached(parent, row, clean=False):
    name = ".ranges-" + Path(row["relative_path"]).name
    if entry(parent, name) is None:
        return 0
    with directory(parent, name) as fd:
        expected = ranges(row)
        if clean:
            recover_temps(fd, expected)
        total = 0
        for n in os.listdir(fd):
            if not clean and re.fullmatch(r"\.tmp-[0-9a-f]{32}", n):
                continue
            st = owned_entry(fd, n)
            require(
                n in expected and st.st_size == expected[n],
                "Unexpected cached range: " + n,
            )
            if clean:
                require(st.st_nlink == 1, "Unexpected cached range hard link")
                GUARD.get()()
                os.unlink(n, dir_fd=fd)
            total += st.st_size
    if clean:
        os.rmdir(name, dir_fd=parent)
    return total


def download_file(root, row, progress):
    path = Path(row["relative_path"])
    size = int(row["bytes"])
    with progress.phase("S3"):
        retry(lambda: confirm_parts(row))
    with directory(root, str(path.parent), True) as parent:
        with directory(parent, ".ranges-" + path.name, True) as cache:
            recover_temps(cache, ranges(row))
            chunks = []
            remaining = size - cached(parent, row)
            for start in range(0, size, CHUNK):
                end = min(size, start + CHUNK) - 1
                name = str(start)
                n = end - start + 1
                chunks.append(name)
                if entry(cache, name) is not None:
                    with file_read(cache, name) as f:
                        require(
                            os.fstat(f.fileno()).st_nlink == 1
                            and os.fstat(f.fileno()).st_size == n,
                            "Damaged cached range " + str(path),
                        )
                    continue

                def save_range():
                    checked_space(root, size + remaining)
                    with fresh(cache) as (tmp, out):
                        request(row, start, end, progress, out)
                        publish(cache, tmp, out, name)

                retry(save_range)
                remaining -= n
            h = Hashes(row)
            with fresh(parent) as (tmp, out):
                for name in chunks:
                    checked_space(root, size - h.size)
                    with file_read(cache, name) as f:
                        for b in iter(lambda: f.read(1024**2), b""):
                            out.write(b)
                            h.add(b)
                            progress.show("assembling " + path.name)
                try:
                    h.finish()
                except ValueError as exc:
                    raise ValueError(
                        "Cached ranges failed integrity for {}. Preserve the cache for review; "
                        "move its .ranges directory aside before retrying.".format(path)
                    ) from exc
                out.flush()
                os.fsync(out.fileno())
                inspect(parent, tmp, row, progress, True)
                publish(parent, tmp, out, path.name)


def manifest_bytes(records):
    buf = io.StringIO()
    w = csv.DictWriter(buf, list(records[0]), delimiter="\t", lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    return buf.getvalue().encode()


def shared_key(row):
    return row["s3_uri"].split("/", 3)[3]


def bytes_row(name, data):
    return dict(
        relative_path=name,
        bytes=str(len(data)),
        etag=hashlib.md5(data).hexdigest(),
        historic_sha256=hashlib.sha256(data).hexdigest(),
    )


def save_private(fd, name, data):
    with fresh(fd) as (tmp, f):
        f.write(data)
        publish(fd, tmp, f, name)


def small_file(fd, name, group_gid=None):
    if entry(fd, name) is None:
        return None
    with file_read(fd, name) as f:
        st = os.fstat(f.fileno())
        require(
            st.st_uid == os.getuid()
            and st.st_nlink == 1
            and allowed_file_mode(st, group_gid),
            "Unsafe metadata file: " + name,
        )
        data = f.read(2**20 + 1)
        require(
            stamp(st) == stamp(os.stat(name, dir_fd=fd, follow_symlinks=False)),
            "Metadata changed: " + name,
        )
    require(len(data) <= 2**20, "Oversized " + name)
    return data


JOURNAL = ".engram-copy.json"


def recover_copy(work, root, group_gid):
    # Only a private record from the writer can authorize unlinking a public temp.
    raw = small_file(work, JOURNAL)
    if raw is None:
        return
    record = json.loads(raw)
    path = Path(record["rel"])
    safe_parts(record["rel"])
    name = record["temp"]
    require(re.fullmatch(r"\.tmp-[0-9a-f]{32}", name), "Invalid copy journal")
    with directory(
        root,
        path.parent.as_posix() if path.parent != Path(".") else "",
        group_gid=group_gid,
    ) as parent:
        require(os.fstat(parent).st_ino == record["parent"], "Copy parent changed")
        with pinned_namespace([(ROOT / path.parent, parent)], False, "recover"):
            st = entry(parent, name)
            if st is not None:
                dest = entry(parent, path.name)
                require(
                    stat.S_ISREG(st.st_mode)
                    and st.st_ino == record["inode"]
                    and st.st_uid == os.getuid()
                    and allowed_file_mode(st, group_gid)
                    and (
                        st.st_nlink == 1
                        or (
                            st.st_nlink == 2
                            and dest is not None
                            and os.path.samestat(st, dest)
                        )
                    ),
                    "Copy temp identity changed",
                )
                os.unlink(name, dir_fd=parent)
            os.fsync(parent)
    os.unlink(JOURNAL, dir_fd=work)
    os.fsync(work)


def copy_verified(work, source_dir, source_name, root, row, sha, progress, group_gid, blocks=None):
    path = Path(row["relative_path"])
    safe_parts(row["relative_path"])
    parent_path = "" if path.parent == Path(".") else str(path.parent)
    with progress.phase("Engram copy"), directory(
        root, parent_path, True, group_gid=group_gid, base_path=ROOT
    ) as parent, pinned_namespace(
        [(ROOT / path.parent, parent)], False, "copy"
    ), (file_read(source_dir, source_name) if blocks is None else nullcontext()) as src:
        with fresh(parent, group_gid) as (tmp, out):
            record = dict(
                rel=str(path),
                parent=os.fstat(parent).st_ino,
                temp=tmp,
                inode=os.fstat(out.fileno()).st_ino,
            )
            save_private(work, JOURNAL, json.dumps(record).encode())
            size = int(row["bytes"])
            left = size
            stream = blocks if blocks is not None else iter(lambda: src.read(CHUNK), b"")
            for block in stream:
                require(0 < len(block) <= left, "Staged source size changed")
                checked_space(parent, left)
                out.write(block)
                left -= len(block)
                progress.show("copying to Engram " + path.name)
            require(left == 0, "Staged source truncated")
            out.flush()
            os.fsync(out.fileno())
            digest, _ = inspect(parent, tmp, row, progress, True, group_gid)
            require(digest == sha, "Engram temporary copy SHA-256 mismatch")
            publish(parent, tmp, out, path.name)
        os.fsync(parent)
        result = inspect(root, str(path), row, progress, True, group_gid)
        require(result[0] == sha, "Published copy SHA-256 mismatch")
        require(result[1][1] == record["inode"], "Published file identity changed")
        GUARD.get()()
    os.unlink(JOURNAL, dir_fd=work)
    os.fsync(work)
    return result


def stage_parent(root, path, create=False):
    return directory(root, str(path.parent) if path.parent != Path(".") else "", create)


def compare_s3_json(row, local_sha, progress):
    """Read the pinned JSON from S3 into memory and require the same verified bytes."""
    size = int(row["bytes"])

    def compare():
        confirm_parts(row)
        with io.BytesIO() as buf:
            request(row, 0, size - 1, progress, buf)
            hashes = Hashes(row)
            hashes.add(buf.getvalue())
            require(hashes.finish() == local_sha, "S3 and local SHA-256 differ")

    try:
        retry(compare)
    except (OSError, ValueError, EOFError, http.client.HTTPException) as exc:
        raise ValueError(f"S3 JSON comparison failed for {row['s3_uri']}: {exc}") from exc


def process(root, shared, rows, verify, work, group_gid=None, timings=False, engine=None, transfer_order=None, *, finalize=False, s3_json=None):
    if s3_json is not None:
        require(finalize and any(r["relative_path"].endswith(".json") and
                s3_json in ("all", r["relative_path"]) for r in rows),
                "Select all or an exact pinned JSON relative path")
    read_only_payloads = verify or finalize
    ordered = rows if transfer_order is None else transfer_order
    progress = engine.progress(ordered, timings) if engine else Progress(rows, timings)
    existing = small_file(root, "manifest.tsv", group_gid)
    private_manifest = small_file(work, "manifest.tsv")
    require(
        not verify or (existing is not None and private_manifest is not None),
        "No completed manifest pair",
    )
    records = []
    stamps = []
    for row in ordered:
        GUARD.get()()
        rel = row["relative_path"]
        path = Path(rel)
        if engine:
            engine.begin_file(row)
        storage = "supplement"
        staged_result = None
        try:
            result = inspect(root, rel, row, progress, True, group_gid)
        except FileNotFoundError:
            key = shared_key(row)
            try:
                result = inspect(shared, key, row, progress, False)
                storage = "shared"
            except (FileNotFoundError, ValueError):
                require(
                    not read_only_payloads and existing is None and private_manifest is None,
                    "Missing/changed input: " + rel,
                )
                with stage_parent(work, path, True) as stage:
                    recover_temps(stage, [path.name])
                    if engine and entry(stage, path.name) is None:
                        result = engine.acquire(work, stage, root, row, progress, group_gid)
                    else:
                        if entry(stage, path.name) is None:
                            with progress.phase("staging"):
                                download_file(work, row, progress)
                        st = owned_entry(stage, path.name)
                        require(
                            st.st_nlink == 1,
                            f"Unexpected staging hard link: {WORK / path}, inode={st.st_ino}, links={st.st_nlink}",
                        )
                        staged_result = inspect(stage, path.name, row, progress, True)
                        result = copy_verified(
                            work,
                            stage,
                            path.name,
                            root,
                            row,
                            staged_result[0],
                            progress,
                            group_gid,
                        )
        real = rel if storage == "supplement" else shared_key(row)
        physical = root if storage == "supplement" else shared
        if rel.endswith(".json") and s3_json in ("all", rel):
            compare_s3_json(row, result[0], progress)
            if s3_json == rel:
                print(f"Matched {row['s3_uri']} | {row['bytes']} bytes | "
                      f"ETag {row['etag']} | SHA-256 {result[0]}", flush=True)
        if not read_only_payloads:
            # A previous job may have stopped after linking the final name.
            with stage_parent(work, path, True) as stage:
                recover_temps(stage, [path.name])
                assembled = entry(stage, path.name) is not None
                if assembled:
                    staged_sha, staged_stamp = staged_result or inspect(
                        stage, path.name, row, progress, True
                    )
                    require(
                        staged_sha == result[0], "Staged and published SHA-256 differ"
                    )
                    require(
                        stamp(owned_entry(stage, path.name)) == staged_stamp,
                        "Staged file changed",
                    )
                if assembled or entry(stage, ".ranges-" + path.name) is not None:
                    GUARD.get()()
                    with directory(
                        physical,
                        str(Path(real).parent),
                        private=storage == "supplement",
                        group_gid=group_gid,
                    ) as published:
                        require(
                            stamp(
                                os.stat(
                                    Path(real).name,
                                    dir_fd=published,
                                    follow_symlinks=False,
                                )
                            )
                            == result[1],
                            "Published file changed before staging cleanup",
                        )
                if assembled:
                    os.unlink(path.name, dir_fd=stage)
                cached(stage, row, clean=True)
        stamps.append((physical, real, result[1], storage == "supplement"))
        records.append(
            dict(
                row,
                observed_sha256=result[0],
                storage=storage,
                effective_path=str(
                    (ROOT if storage == "supplement" else SHARED) / real
                ),
                etag_part_bytes=str(PART) if "-" in row["etag"] else "",
            )
        )
        progress.done += int(row["bytes"])
        progress.files += 1
        if engine:
            engine.end_file(row, progress)
        progress.report_timings(rel)
        if progress.files < len(rows):
            progress.show("verified " + real)
    for fd, rel, expected, managed in stamps:
        path = Path(rel)
        with directory(
            fd, str(path.parent) if path.parent != Path(".") else "", private=managed, group_gid=group_gid
        ) as parent:
            observed = stamp(os.stat(path.name, dir_fd=parent, follow_symlinks=False))
            if observed != expected:
                fields = ("dev", "ino", "size", "mtime_ns", "ctime_ns")
                changes = ", ".join(f"{key} {old} -> {new}" for key, old, new
                                    in zip(fields, expected, observed) if old != new)
                raise ValueError(f"Input changed: {rel} ({changes})")
    GUARD.get()()
    if transfer_order is not None:
        by_path = {r["relative_path"]: r for r in records}
        records = [by_path[r["relative_path"]] for r in rows]
    data = manifest_bytes(records)
    for saved in (existing, private_manifest):
        require(
            saved is None or saved == data,
            "Manifest differs from plan or verified files",
        )
    if private_manifest is None:
        save_private(work, "manifest.tsv", data)
    if existing is None:
        row = bytes_row("manifest.tsv", data)
        copy_verified(
            work,
            work,
            "manifest.tsv",
            root,
            row,
            row["historic_sha256"],
            progress,
            group_gid,
        )
    require(
        small_file(root, "manifest.tsv", group_gid)
        == small_file(work, "manifest.tsv")
        == data,
        "Manifest readback mismatch",
    )
    if finalize:
        if s3_json is not None:
            count = sum(r["relative_path"].endswith(".json") and s3_json in ("all", r["relative_path"])
                        for r in records)
            print(f"Live S3 JSONs matched: {count}", flush=True)
        print(f"Verified manifest pair SHA-256: {hashlib.sha256(data).hexdigest()}", flush=True)
    progress.show("manifest verified", True)


@contextmanager
def workspace(action):
    create = action != "verify"
    home = os.open(str(WORK.parent), DIR)
    try:
        st = os.fstat(home)
        require(
            st.st_uid == os.getuid() and not st.st_mode & 0o022,
            "Unsafe /share personal home",
        )
        opts = (
            subprocess.check_output(
                ["findmnt", "-n", "-T", str(WORK.parent), "-o", "OPTIONS"],
                universal_newlines=True,
            )
            .strip()
            .split(",")
        )
        require(
            (not create or "rw" in opts)
            and not {"nolock", "local_lock=flock", "local_lock=all"}.intersection(opts),
            "Personal storage is read-only or has client-local locking",
        )
        with directory(home, WORK.name, create) as work:
            require(
                stat.S_IMODE(os.fstat(work).st_mode) == 0o700,
                "Staging root requires mode 0700",
            )
            flags = os.O_RDWR | os.O_CREAT if create else os.O_RDONLY
            lock = os.open(
                ".download.lock",
                flags | os.O_NONBLOCK | os.O_NOFOLLOW,
                0o600,
                dir_fd=work,
            )
            try:
                st = os.fstat(lock)
                require(
                    stat.S_ISREG(st.st_mode)
                    and st.st_uid == os.getuid()
                    and stat.S_IMODE(st.st_mode) == 0o600
                    and st.st_nlink == 1,
                    "Unsafe staging lock",
                )
                fcntl.flock(
                    lock, (fcntl.LOCK_EX if create else fcntl.LOCK_SH) | fcntl.LOCK_NB
                )
                with pinned_namespace(
                    [(WORK.parent, home), (WORK, work)], False, action
                ):
                    yield work
            finally:
                os.close(lock)
    finally:
        os.close(home)


def main(transfer_factory=None, connection_choices=("auto", "1", "2", "4", "8"), staging_slots=1):
    description = "Pipelined LAION-fMRI supplement download with one-file lookahead." if staging_slots == 2 else __doc__
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("action", choices=["check", "download", "verify", "finalize"])
    parser.add_argument("--timings", action="store_true", help="report transfer and verification timings per verified object")
    if transfer_factory:
        parser.add_argument("--connections", choices=connection_choices, default="auto")
    parser.add_argument("--s3-json", nargs="?", const="all", metavar="PLAN_RELATIVE_PATH",
                        help="during finalize, compare one pinned JSON or all JSONs to live S3")
    args = parser.parse_args()
    action = args.action
    if args.s3_json is not None and action != "finalize":
        parser.error("--s3-json requires finalize")
    rows = load_plan()
    report_quota()
    mount_check(action != "verify")
    os.umask(0o077)
    mount = os.open(str(MOUNT), DIR)
    try:
        mount_check(action != "verify")
        mount_mode = os.fstat(mount).st_mode
        with directory(mount, NFS["user"], private=False) as home:
            exception = bool(mount_mode & 0o022 and not mount_mode & stat.S_ISVTX)
            if exception:
                check_axon_exception(mount, home)
            require(
                os.fstat(home).st_uid == os.getuid()
                and (exception or not os.fstat(home).st_mode & 0o022),
                "Unsafe personal directory",
            )
            gid = os.fstat(home).st_gid if exception else None
            with workspace(action) as work, supplement_tree(
                home, action in ("check", "download"), exception
            ) as (datasets, root):
                anchors = [
                    (MOUNT, mount),
                    (ROOT.parent.parent, home),
                    (ROOT.parent, datasets),
                    (ROOT, root),
                ]
                transfer = (transfer_factory(args.connections) if transfer_factory and action == "download" else nullcontext())
                with pinned_namespace(anchors, exception, action), transfer as engine:
                    with engine.recovery.record_to(work) if engine else nullcontext():
                        execute(action, root, mount, rows, work, gid, args.timings, engine, staging_slots, s3_json=args.s3_json)
    finally:
        os.close(mount)


def preflight_copy(work, root, group_gid):
    data = secrets.token_bytes(4096)
    dirname = ".probe-" + secrets.token_hex(16)
    GUARD.get()()
    os.mkdir(dirname, 0o700, dir_fd=root)
    name = "sample"
    rel = dirname + "/" + name
    row = bytes_row(rel, data)
    progress = Progress([row])
    with directory(root, dirname, group_gid=group_gid) as probe_dir, pinned_namespace(
        [(ROOT / dirname, probe_dir)], False, "check"
    ):
        with fresh(work) as (source, f):
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            sha, _ = inspect(work, source, row, progress, True)
            result = copy_verified(
                work, work, source, root, row, sha, progress, group_gid
            )
            try:
                copy_verified(work, work, source, root, row, sha, progress, group_gid)
            except FileExistsError as exc:
                require(exc.filename2 == name, "Unexpected preflight collision")
                recover_copy(work, root, group_gid)
            else:
                raise ValueError("Destination accepted a duplicate publication")
            require(
                inspect(root, rel, row, progress, True, group_gid) == result,
                "Collision changed the published probe",
            )
            GUARD.get()()
            os.unlink(name, dir_fd=probe_dir)
            os.fsync(probe_dir)
        probe_identity = os.fstat(probe_dir)
    GUARD.get()()
    require(
        os.path.samestat(
            probe_identity, os.stat(dirname, dir_fd=root, follow_symlinks=False)
        ),
        "Probe directory changed",
    )
    os.rmdir(dirname, dir_fd=root)
    os.fsync(root)


def execute(action, root, mount, rows, work, group_gid=None, timings=False, engine=None, staging_slots=1, *, s3_json=None):
    if action == "finalize":
        # Only a previous manifest publication may need recovery in this mode.
        recover_temps(work, [JOURNAL, "manifest.tsv"])
        raw = small_file(work, JOURNAL)
        require(raw is None or json.loads(raw).get("rel") == "manifest.tsv",
                "Pending payload copy journal; resume the original download first")
        recover_copy(work, root, group_gid)
    if action in ("check", "download"):
        recover_temps(work, [JOURNAL, "manifest.tsv"])
        recover_copy(work, root, group_gid)
        needed = 0
        staging_needs = []
        for row in rows:
            path = Path(row["relative_path"])
            size = int(row["bytes"])
            try:
                with directory(root, str(path.parent), group_gid=group_gid) as parent:
                    st = entry(parent, path.name)
            except FileNotFoundError:
                st = None
            if st is not None:
                require(
                    stat.S_ISREG(st.st_mode) and st.st_size == size,
                    "Unexpected destination " + str(path),
                )
                if engine:
                    engine.credit[row["relative_path"]] = size
                continue
            needed += size
            try:
                with stage_parent(work, path) as parent:
                    recover_temps(parent, [path.name])
                    assembled = entry(parent, path.name)
                    credit = size if assembled else cached(parent, row)
            except FileNotFoundError:
                assembled, credit = None, 0
            if engine:
                engine.credit[row["relative_path"]] = credit
            remaining = size - credit
            if not engine and staging_slots == 1 and not assembled:
                remaining += size
            staging_needs.append(remaining)
        for label, fd, amount in (
            ("Personal staging", work, sum(sorted(staging_needs, reverse=True)[:staging_slots])),
            ("Engram", root, needed),
        ):
            free = checked_space(fd, amount)
            print(
                f"{label}: {free} available bytes, {amount} required + {RESERVE} reserve",
                flush=True,
            )
        if action == "check":
            with directory(mount, NFS["shared_relative"], private=False):
                preflight_copy(work, root, group_gid)
            print(
                "Preflight passed: 4096 staging bytes persisted, copied, rehashed, collision-tested and removed."
            )
            return
    with directory(
        mount, NFS["shared_relative"], private=False
    ) as shared:
        if engine and staging_slots == 2:
            with engine.schedule(work, root, shared, rows, group_gid) as ordered:
                process(root, shared, rows, False, work, group_gid, timings, engine, ordered)
        else:
            process(root, shared, rows, action == "verify", work, group_gid, timings, engine,
                    finalize=action == "finalize", s3_json=s3_json)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Stopped; complete cached ranges remain available.")
    except (
        OSError,
        ValueError,
        RuntimeError,
        EOFError,
        http.client.HTTPException,
        subprocess.SubprocessError,
    ) as exc:
        sys.exit("Stopped: " + str(exc))
