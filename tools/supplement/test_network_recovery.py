"""Exercise the production TLS/CONNECT pool with real peer disconnects, offline."""
from contextlib import ExitStack
import errno
import hashlib
import json
import os
import select
import struct
from pathlib import Path
import socket
import ssl
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import urllib3
import download as d
import download_fast as fast
import download_pipeline as pipe
import network_recovery as net
import test_download as legacy


class LocalSocket(socket.socket):
    """The sandbox allows write(2) on connected local pairs for the CONNECT handshake."""

    def getsockopt(self, level, option, *args):
        if (level, option) == (socket.SOL_SOCKET, socket.SO_TYPE):
            return self.type
        return super().getsockopt(level, option, *args)

    def sendall(self, data):
        view = memoryview(data)
        while view:
            view = view[os.write(self.fileno(), view) :]


class FaultProxy:
    """A loopback CONNECT proxy and TLS origin in one peer (no external forwarding)."""

    def __init__(self, context, row, payload):
        self.context, self.row, self.payload = context, row, payload
        self.stack = ExitStack()
        self.lock = threading.Lock()
        self.events = []
        self.errors = []
        self.fail = {}
        self.threads = []
        self.closing = threading.Event()
        self.connected = 0
        self.endpoint = "https://localhost/"
        try:
            listener = self.stack.enter_context(socket.socket())
            listener.bind(("127.0.0.1", 0))
            listener.listen(32)
        except PermissionError:
            # Sandbox forbids TCP sockets and bind. Substitute only dial(), below TLS.
            self.mode = "kernel socketpair"
            # A connected, unnamed Unix pair has the empty string as its peer.
            self.stack.enter_context(
                patch.object(ssl.SSLSocket, "getpeername", lambda sock: "")
            )
            port = 18765
            self.stack.enter_context(
                patch("urllib3.util.connection.create_connection", self.dial)
            )
        else:
            self.mode = "TCP loopback"
            port = listener.getsockname()[1]
            listener.settimeout(0.1)

            def accept():
                while not self.closing.is_set():
                    try:
                        peer, _ = listener.accept()
                    except socket.timeout:
                        continue
                    self.start(peer)

            self.listener_thread = threading.Thread(target=accept, daemon=True)
            self.listener_thread.start()
        self.stack.enter_context(
            patch.object(
                fast, "getproxies", return_value={"https": f"http://127.0.0.1:{port}"}
            )
        )
        self.stack.enter_context(patch.object(fast, "proxy_bypass", return_value=False))
        self.stack.enter_context(patch.object(d, "ENDPOINT", self.endpoint))

    def dial(self, address, timeout, **kwargs):
        assert address[0] == "127.0.0.1"
        client, peer = socket.socketpair()
        client, peer = (
            LocalSocket(socket.AF_UNIX, socket.SOCK_STREAM, 0, s.detach())
            for s in (client, peer)
        )
        client.settimeout(timeout)
        self.start(peer)
        return client

    def start(self, peer):
        with self.lock:
            self.connected += 1
            serial = self.connected
            t = threading.Thread(target=self.handle, args=(peer, serial), daemon=True)
            self.threads.append(t)
        t.start()

    def action(self, stage, serial):
        with self.lock:
            self.events.append((stage, serial))
            actions = self.fail.get(stage)
            return actions.pop(0) if actions else None

    @staticmethod
    def headers(stream):
        first = stream.readline(4096)
        if not first:
            return None, {}
        headers = {}
        for line in stream:
            if line == b"\r\n":
                break
            key, value = line.decode().split(":", 1)
            headers[key.lower()] = value.strip()
        return first.split()[0].decode(), headers

    def handle(self, peer, serial):
        try:
            with peer:
                peer.settimeout(3)
                with self.lock:
                    reset = bool(self.fail.get("reset-before-CONNECT"))
                    if reset:
                        self.fail["reset-before-CONNECT"].pop()
                if reset:
                    # Close with the request unread: Unix stream returns ECONNRESET.
                    # SO_LINGER enforces RST on TCP loopback too.
                    assert select.select([peer], [], [], 2)[0]
                    if self.mode == "TCP loopback":
                        peer.setsockopt(
                            socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
                        )
                    return
                with peer.makefile("rb") as stream:
                    method, _ = self.headers(stream)
                assert method == "CONNECT"
                action = self.action("CONNECT", serial)
                if action == "drop":
                    return
                if isinstance(action, int):
                    peer.sendall(f"HTTP/1.1 {action} Proxy\r\n\r\n".encode())
                    return
                peer.sendall(b"HTTP/1.1 200 Tunnel established\r\n\r\n")
                with self.context.wrap_socket(
                    peer, server_side=True
                ) as tls, tls.makefile("rb") as stream:
                    while True:
                        method, headers = self.headers(stream)
                        if not method:
                            return
                        assert headers["if-match"] == '"' + self.row["etag"] + '"'
                        fields = {"ETag": headers["if-match"]}
                        if method == "HEAD":
                            name, payload, status = "HEAD", b"", 200
                            fields.update(
                                {
                                    "Content-Length": str(d.PART),
                                    "x-amz-mp-parts-count": "3",
                                }
                            )
                        else:
                            name = headers["range"]
                            start, end = map(int, name[6:].split("-"))
                            payload = self.payload[start : end + 1]
                            status = 206
                            fields.update(
                                {
                                    "Content-Length": str(len(payload)),
                                    "Content-Range": f"bytes {start}-{end}/{len(self.payload)}",
                                }
                            )
                        action = self.action(name, serial)
                        if action == "drop":
                            return
                        if action == "stall":
                            self.closing.wait(1.5)
                            return
                        if action in (412, 503):
                            tls.sendall(
                                f"HTTP/1.1 {action} Status\r\nContent-Length: 0\r\n\r\n".encode()
                            )
                            continue
                        if action == "bad-etag":
                            fields["ETag"] = '"incorrect"'
                        msg = (
                            f"HTTP/1.1 {status} OK\r\n"
                            + "".join(f"{k}: {v}\r\n" for k, v in fields.items())
                            + "\r\n"
                        )
                        tls.sendall(msg.encode())
                        if action in ("cut-body", "stall-body"):
                            tls.sendall(payload[: len(payload) // 2])
                            if action == "stall-body":
                                self.closing.wait(1.5)
                            return
                        tls.sendall(payload)
        except (ConnectionError, socket.timeout, ssl.SSLError):
            pass
        except Exception as exc:
            self.errors.append(exc)

    def close(self):
        self.closing.set()
        if hasattr(self, "listener_thread"):
            self.listener_thread.join(2)
        for t in self.threads:
            t.join(4)
        self.stack.close()
        assert not self.errors, self.errors


class RecoveryTests(unittest.TestCase):
    setUp = legacy.Audit.setUp
    response = legacy.Audit.response

    @classmethod
    def setUpClass(cls):
        cls.keys = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.keys.cleanup)
        cert, key = [
            str(Path(cls.keys.name) / name) for name in ("cert.pem", "key.pem")
        ]
        subprocess.run(
            [
                "openssl",
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-days",
                "1",
                "-subj",
                "/CN=localhost",
                "-addext",
                "subjectAltName=DNS:localhost",
                "-keyout",
                key,
                "-out",
                cert,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        cls.server_tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        cls.server_tls.load_cert_chain(cert, key)
        cls.client_tls = ssl.create_default_context(cafile=cert)

    def setup_transfer(self, mode="pipeline", trusted=True):
        part = 2**21
        payload = b"".join(bytes([i]) * part for i in range(3))
        etag = (
            hashlib.md5(
                b"".join(
                    hashlib.md5(payload[i : i + part]).digest()
                    for i in range(0, len(payload), part)
                )
            ).hexdigest()
            + "-3"
        )
        row = dict(
            self.row,
            bytes=str(len(payload)),
            etag=etag,
            historic_sha256=hashlib.sha256(payload).hexdigest(),
        )
        self.seed = self.work / "version/data/.ranges-file"
        with d.directory(self.w, "version/data/.ranges-file", True) as cache:
            d.save_private(cache, "0", payload[:part])
        stack = ExitStack()
        self.addCleanup(stack.close)
        for obj, attr, value in [
            (d, "PART", part),
            (d, "CHUNK", part),
            (net, "BASE_DELAY", 0.004),
            (net, "MAX_DELAY", 0.02),
        ]:
            stack.enter_context(patch.object(obj, attr, value))
        proxy = FaultProxy(self.server_tls, row, payload)
        stack.callback(proxy.close)
        if trusted:
            stack.enter_context(
                patch.object(
                    fast.ssl, "create_default_context", return_value=self.client_tls
                )
            )
        e = stack.enter_context(
            pipe.Pipeline("4") if mode == "pipeline" else fast.Transfer("4")
        )
        stack.enter_context(e.recovery.record_to(self.w))
        log = e.recovery.event

        def bounded(event, **fields):
            if fields.get("retry", 0) > 20:
                self.fail(f"test fault did not clear: {fields}")
            log(event, **fields)

        stack.enter_context(patch.object(e.recovery, "event", bounded))
        # Use real socket read timeouts, shortened only for the local fault test.
        opener = e.transport.open
        stack.enter_context(
            patch.object(e.transport, "open", lambda req, timeout: opener(req, 0.4))
        )

        def run(rows=None):
            rows = rows or [row]
            if mode == "pipeline":
                with e.schedule(self.w, self.a, self.b, rows, None) as order:
                    d.process(
                        self.a,
                        self.b,
                        rows,
                        False,
                        self.w,
                        engine=e,
                        transfer_order=order,
                    )
            else:
                d.process(self.a, self.b, rows, False, self.w, engine=e)

        return e, proxy, run, row, payload

    def records(self):
        (file,) = (self.work / ".network-logs-v1").glob("*.jsonl")
        return [json.loads(line) for line in file.read_text().splitlines()]

    def test_proxy_outage_past_old_limit_then_head_get_and_body_recover(self):
        e, server, run, row, payload = self.setup_transfer()
        mid = "bytes=2097152-4194303"
        server.fail = {
            "CONNECT": ["drop"] * 8 + [503],
            "HEAD": ["drop", "stall"],
            mid: ["drop", "cut-body", "stall-body", 503],
        }
        run()
        records = self.records()
        self.assertEqual(sum(r["event"] == "retry" for r in records), 15)
        self.assertTrue(any("ProxyError" in r.get("reason", "") for r in records))
        self.assertTrue(any("Timeout" in r.get("reason", "") for r in records))
        self.assertTrue(any(r.get("phase") == "GET-body" for r in records))
        self.assertEqual(
            [r["retries"] for r in records if r["event"] == "recovered"], [11, 4]
        )
        self.assertEqual(e.recovery.limit, 1)
        self.assertEqual(e.meter.available, len(payload))
        self.assertEqual(e.meter.done, len(payload))
        self.assertGreater(e.meter.wire, len(payload) - d.CHUNK)
        self.assertEqual(self.final.read_bytes(), payload)
        self.assertNotIn("bytes=0-2097151", [key for key, _ in server.events])
        ids = [conn for key, conn in server.events if key == mid]
        self.assertEqual(len(set(ids[:4])), 4)  # each failed physical socket replaced
        d.process(self.a, self.b, [row], True, self.w)

    def test_fast_entry_body_disconnect_recovers_and_other_range_is_not_refetched(self):
        e, server, run, row, payload = self.setup_transfer("fast")
        mid = "bytes=2097152-4194303"
        server.fail = {mid: ["cut-body"]}
        run()
        self.assertEqual(len({conn for key, conn in server.events if key == mid}), 2)
        self.assertEqual(
            sum(key.startswith("bytes=4194304") for key, _ in server.events), 1
        )
        self.assertEqual(self.final.read_bytes(), payload)
        self.assertEqual(self.records()[-1]["event"], "recovered")
        d.process(self.a, self.b, [row], True, self.w)

    def test_real_412_is_terminal(self):
        _, server, run, _, _ = self.setup_transfer()
        server.fail = {"HEAD": [412]}
        with self.assertRaises(HTTPError) as caught:
            run()
        self.assertEqual(caught.exception.code, 412)
        self.assertEqual(len(server.events), 2)
        self.assertFalse((self.work / ".network-logs-v1").exists())
        self.assertTrue((self.seed / "0").exists())
        self.assertFalse(self.final.exists())

    def test_proxy_407_is_terminal(self):
        _, server, run, _, _ = self.setup_transfer()
        server.fail = {"CONNECT": [407]}
        with self.assertRaises(Exception) as caught:
            run()
        self.assertIn("407", str(caught.exception))
        self.assertEqual(server.connected, 1)

    def test_untrusted_tls_is_terminal(self):
        _, server, run, _, _ = self.setup_transfer(trusted=False)
        with self.assertRaises(urllib3.exceptions.HTTPError):
            run()
        self.assertEqual(server.connected, 1)
        self.assertFalse(self.final.exists())

    def test_bad_etag_and_storage_timeout_do_not_retry(self):
        _, server, run, _, _ = self.setup_transfer()
        name = "bytes=2097152-4194303"
        server.fail = {name: ["bad-etag"]}
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            run()
        self.assertEqual(sum(key == name for key, _ in server.events), 1)
        with patch.object(
            d, "publish", side_effect=TimeoutError(errno.ETIMEDOUT, "NFS write timeout")
        ), self.assertRaises(TimeoutError):
            run()
        self.assertFalse((self.work / ".network-logs-v1").exists())
        self.assertFalse(self.final.exists())

    def test_cancel_interrupts_long_backoff_and_gate(self):
        r = net.Recovery()
        cancel = threading.Event()
        entered = threading.Event()
        errors = []

        def unavailable():
            entered.set()
            raise net.NetworkFailure("GET", "temporary", 120)

        def run():
            try:
                r.run(unavailable, "fixture", "0-3", 4, cancel)
            except InterruptedError:
                errors.append(True)

        t = threading.Thread(target=run)
        t.start()
        self.assertTrue(entered.wait(1))
        cancel.set()
        t.join(2)
        self.assertFalse(t.is_alive())
        self.assertTrue(errors)
        self.assertEqual(r.active, 0)

    def test_peer_reset_and_prefetched_range_recovery(self):
        e, server, run, row, payload = self.setup_transfer()
        before = dict(
            row, relative_path="version/data/first", s3_uri="s3://laion-fmri/data/first"
        )
        with d.directory(self.w, "version/data/.ranges-first", True) as fd:
            for start in range(0, len(payload), d.CHUNK):
                d.save_private(fd, str(start), payload[start : start + d.CHUNK])
        server.fail = {
            "reset-before-CONNECT": [True],
            "bytes=2097152-4194303": ["cut-body"],
        }
        run([before, row])
        records = self.records()
        self.assertTrue(
            any("ConnectionResetError" in r.get("reason", "") for r in records)
        )
        self.assertTrue(
            any(
                r["event"] == "recovered" and r["uri"] == row["s3_uri"] for r in records
            )
        )
        self.assertEqual(e.meter.done, 2 * len(payload))
        self.assertEqual(self.final.read_bytes(), payload)
        d.process(self.a, self.b, [before, row], True, self.w)

    def test_classifies_wrapped_errors_and_server_backoff(self):
        errs = urllib3.exceptions
        for err in (
            ConnectionResetError(),
            BrokenPipeError(),
            TimeoutError(),
            socket.gaierror(socket.EAI_AGAIN, "temporary"),
        ):
            self.assertTrue(net.network_reason(errs.ProxyError("failed", err), errs))
        for err in (
            PermissionError(errno.EPERM, "denied"),
            ssl.SSLCertVerificationError("bad cert"),
            OSError("Tunnel connection failed: 403 Forbidden"),
            socket.gaierror(socket.EAI_NONAME, "unknown host"),
        ):
            self.assertIsNone(net.network_reason(errs.ProxyError("failed", err), errs))
        self.assertEqual(net.retry_after_seconds("10"), 10)
        self.assertEqual(net.retry_after_seconds("bad header"), 0)

    def test_reduced_gate_still_applies_after_requested_limit_increases(self):
        from concurrent.futures import ThreadPoolExecutor

        r = net.Recovery()
        count = 0

        def flaky():
            nonlocal count
            count += 1
            if count <= 2:
                raise net.NetworkFailure("GET-body", "reset")

        with patch.object(net, "BASE_DELAY", 0):
            r.run(flaky, "fixture", "0-3", 4)
        self.assertEqual(r.limit, 2)
        entered = threading.Barrier(3, timeout=2)
        release = threading.Event()
        lock = threading.Lock()
        active = peak = calls = 0

        def transfer():
            nonlocal active, peak, calls
            with lock:
                active += 1
                calls += 1
                early = calls <= 2
                peak = max(peak, active)
            if early:
                entered.wait()
                release.wait(2)
            with lock:
                active -= 1

        with ThreadPoolExecutor(8) as pool:
            tasks = [
                pool.submit(r.run, transfer, "fixture", str(i), 16) for i in range(8)
            ]
            try:
                entered.wait()
                self.assertEqual(r.active, 2)
            finally:
                release.set()
            for task in tasks:
                task.result(timeout=3)
        self.assertEqual(peak, 2)
