"""Retry transport failures at a complete-range boundary, under one process-wide gate."""
from contextlib import contextmanager, ExitStack
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import errno
import http.client
import json
import os
import random
import re
import secrets
import socket
import ssl
import threading
import time

import download as d

RETRY_STATUS = {408, 429, 500, 502, 503, 504}
BASE_DELAY = 1.0
MAX_DELAY = 120.0


class NetworkFailure(Exception):
    def __init__(self, phase, reason, retry_after=0):
        super().__init__(reason)
        self.phase = phase
        self.retry_after = retry_after


def retry_after_seconds(value):
    if not value:
        return 0
    try:
        if value.strip().isdigit():
            return int(value)
        return max(0, parsedate_to_datetime(value).timestamp() - time.time())
    except (ValueError, TypeError, OverflowError, OSError):
        return 0


def network_reason(exc, errors):
    """Classify exceptions only at the socket boundary, before local writes."""
    chain = []
    pending = [exc]
    while pending:
        error = pending.pop()
        if any(error is seen for seen in chain):
            continue
        chain.append(error)
        children = [
            child
            for child in (
                getattr(error, "original_error", None),
                getattr(error, "reason", None),
                error.__cause__,
                *error.args,
            )
            if isinstance(child, BaseException)
        ]
        if children:
            pending.extend(children)
        elif (
            isinstance(error, errors.HTTPError)
            and error.__context__
            and not error.__suppress_context__
        ):
            pending.append(error.__context__)

    names = " / ".join(type(error).__name__ for error in chain)
    if any(
        isinstance(error, OSError)
        and error.errno
        in {
            errno.EPERM,
            errno.EACCES,
            errno.EDQUOT,
            errno.ENOSPC,
            errno.EMFILE,
            errno.ENFILE,
            errno.EINVAL,
        }
        for error in chain
    ):
        return None
    for error in chain:
        # Python's CONNECT handshake exposes the proxy status only in this OSError.
        if isinstance(error, OSError):
            match = re.match(r"Tunnel connection failed: (\d{3})\b", str(error))
            if match:
                code = int(match[1])
                return f"{names} HTTP {code}" if code in RETRY_STATUS else None

    if any(
        isinstance(error, (ssl.SSLCertVerificationError, ssl.CertificateError))
        for error in chain
    ):
        return None
    if any(isinstance(error, (errors.SSLError, ssl.SSLError)) for error in chain):
        if not any(
            isinstance(error, (ssl.SSLEOFError, ssl.SSLZeroReturnError))
            for error in chain
        ):
            return None
    for error in chain:
        if isinstance(
            error,
            (
                TimeoutError,
                ConnectionError,
                http.client.RemoteDisconnected,
                http.client.IncompleteRead,
                ssl.SSLEOFError,
                ssl.SSLZeroReturnError,
            ),
        ):
            return names
        if isinstance(error, socket.gaierror):
            return names if error.errno == socket.EAI_AGAIN else None
        if isinstance(error, OSError) and error.errno in {
            errno.ENETUNREACH,
            errno.EHOSTUNREACH,
            errno.ENETDOWN,
            errno.ETIMEDOUT,
        }:
            return f"{names} errno={error.errno}"
    if any(isinstance(error, errors.TimeoutError) for error in chain):
        return names
    return None


@contextmanager
def network_io(phase, errors):
    try:
        yield
    except (OSError, http.client.HTTPException, errors.HTTPError) as exc:
        reason = network_reason(exc, errors)
        if reason is None:
            raise
        raise NetworkFailure(phase, reason) from exc


class Recovery:
    def __init__(self):
        self.cv = threading.Condition()
        self.active = 0
        self.limit = None
        self.not_before = 0.0
        self.failures = self.recent = 0
        self.last_error = float("-inf")
        self.stack = self.log = None

    @contextmanager
    def record_to(self, work):
        with ExitStack() as stack:
            self.stack, self.work = stack, work
            try:
                yield
            finally:
                self.stack = self.log = None

    def event(self, event, **fields):
        record = dict(
            utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            event=event,
            **fields,
        )
        line = json.dumps(record, ensure_ascii=True)
        if self.stack is not None:
            if self.log is None:
                folder = self.stack.enter_context(
                    d.directory(self.work, ".network-logs-v1", True)
                )
                name = secrets.token_hex(12) + ".jsonl"
                d.GUARD.get()()
                fd = os.open(
                    name,
                    os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_WRONLY,
                    0o600,
                    dir_fd=folder,
                )
                self.log = self.stack.enter_context(
                    os.fdopen(fd, "w", encoding="ascii")
                )
                st = d.owned_entry(folder, name)
                d.require(
                    st.st_nlink == 1 and os.path.samestat(st, os.fstat(fd)),
                    "Unsafe network log",
                )
                print(
                    f"Network event log: {d.WORK}/.network-logs-v1/{name}", flush=True
                )
            self.log.write(line + "\n")
            self.log.flush()
            os.fsync(self.log.fileno())
        print("Network " + line, flush=True)

    def capacity(self, requested):
        return min(self.limit or requested, requested)

    def run(self, operation, uri, byte_range, requested, cancel=None):
        retries = 0
        while True:
            with self.cv:
                while True:
                    if cancel is not None and cancel.is_set():
                        raise InterruptedError("Network retry cancelled")
                    delay = self.not_before - time.monotonic()
                    if delay <= 0 and self.active < self.capacity(requested):
                        self.active += 1
                        break
                    self.cv.wait(min(0.5, delay) if delay > 0 else 0.5)
            try:
                result = operation()
            except (NetworkFailure, d.ShortResponse) as exc:
                retries += 1
                with self.cv:
                    now = time.monotonic()
                    self.recent = self.recent + 1 if now - self.last_error <= 300 else 1
                    self.last_error = now
                    self.failures += 1
                    old = self.capacity(requested)
                    if self.recent >= 2:
                        self.limit = max(1, old // 2)
                        self.recent = 0
                    ceiling = min(
                        MAX_DELAY,
                        BASE_DELAY * 2 ** min(16, max(retries, self.failures) - 1),
                    )
                    delay = max(
                        random.uniform(ceiling / 2, ceiling),
                        getattr(exc, "retry_after", 0),
                    )
                    self.not_before = max(self.not_before, now + delay)
                    self.event(
                        "retry",
                        uri=uri,
                        range=byte_range,
                        retry=retries,
                        phase=getattr(exc, "phase", "response-body"),
                        reason=str(exc),
                        backoff_s=round(self.not_before - now, 3),
                        previous_limit=old,
                        limit=self.capacity(requested),
                    )
            else:
                with self.cv:
                    self.failures = 0
                    if retries:
                        self.event(
                            "recovered",
                            uri=uri,
                            range=byte_range,
                            retries=retries,
                            limit=self.capacity(requested),
                        )
                return result
            finally:
                with self.cv:
                    self.active -= 1
                    self.cv.notify_all()
