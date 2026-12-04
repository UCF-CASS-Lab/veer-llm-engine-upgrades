"""Keeper: a per-GPU daemon that owns physical GPU memory and hands it out as file descriptors.

It creates memory with cuMemCreate, exports each chunk as a POSIX FD over a Unix socket (SCM_RIGHTS), and
stores small JSON metadata. It never maps memory, needs no CUDA context and never imports torch or vLLM,
so it survives (and never needs) vLLM upgrades.

Run one per GPU, with that GPU visible as device 0:
    CUDA_VISIBLE_DEVICES=<gpu-uuid> .venv/bin/python -m veer.keeper

Protocol: each message is a 4-byte big-endian length plus a JSON body; FDs ride on the same sendmsg.
Requests are {"op": ..., **args}; replies are {"ok": true, ...} or {"error": "..."}.
"""

import getpass
import json
import os
import signal
import socket
import stat
import struct
import sys
import threading
from dataclasses import dataclass, field, replace

from veer import vmm

MAX_FDS = 253  # Linux accepts at most 253 FDs per SCM_RIGHTS message


def socket_path(gpu_uuid: str) -> str:
    base = os.environ.get("VEER_SOCKET_DIR", f"/tmp/veer-{getpass.getuser()}")
    return f"{base}/keeper-{gpu_uuid}.sock"


def ensure_socket_dir(directory: str) -> None:
    os.makedirs(directory, mode=0o700, exist_ok=True)
    info = os.lstat(directory)
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise PermissionError(f"Keeper socket directory must be private and owned by this user: {directory}")


def send_msg(sock: socket.socket, obj: dict, fds: list[int] = ()) -> None:
    assert len(fds) <= MAX_FDS
    body = json.dumps(obj).encode()
    data = struct.pack("!I", len(body)) + body
    sent = socket.send_fds(sock, [data], list(fds))
    if sent < len(data):
        sock.sendall(data[sent:])


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        part = sock.recv(n - len(buf))
        if not part:
            raise ConnectionError("keeper connection closed")
        buf += part
    return buf


def recv_msg(sock: socket.socket) -> tuple[dict, list[int]]:
    # FDs arrive with the first bytes of the message, so read the length header with recv_fds.
    head, fds, flags, _ = socket.recv_fds(sock, 4, MAX_FDS)
    if flags & socket.MSG_CTRUNC:
        for fd in fds:
            os.close(fd)
        raise ConnectionError("truncated keeper descriptors")
    if not head:
        raise ConnectionError("keeper connection closed")
    try:
        head += _recv_exact(sock, 4 - len(head))
        return json.loads(_recv_exact(sock, struct.unpack("!I", head)[0])), fds
    except Exception:
        for fd in fds:
            os.close(fd)
        raise


@dataclass
class Alloc:
    tag: str
    size: int  # rounded up to a multiple of chunk
    chunk: int
    handles: list  # one per chunk; None while released
    extents: dict[int, int] = field(default_factory=dict)


class Keeper:
    """Allocation table plus the request handlers. One lock: requests are rare and cheap."""

    def __init__(self, device: int = 0):
        vmm.init()
        self.device = device
        self.granularity = vmm.granularity(device)
        self.allocs: dict[int, Alloc] = {}
        self.meta: dict[str, object] = {}
        self.next_id = 1
        self.lock = threading.Lock()
        self.revision = 0
        self.moves = {}
        self.next_move = 1

    def _mutating(self):
        self.revision += 1
        self.moves.clear()

    def _batch(self, chunks):
        pairs = [tuple(p) for p in chunks]
        assert len(set(pairs)) == len(pairs), "duplicate batch chunk"
        for aid, c in pairs:
            a = self._get(aid)
            assert type(c) is int and 0 <= c < len(a.handles), "chunk outside allocation"
        return pairs

    def _runs(self, chunks):
        """Validate complete physical extents and yield (id, first, count)."""
        groups = {}
        for aid, c in self._batch(chunks):
            groups.setdefault(aid, set()).add(c)
        for aid, selected in groups.items():
            a = self._get(aid)
            covered = set()
            for start, count in a.extents.items():
                extent = set(range(start, start + count))
                if selected & extent:
                    assert extent <= selected, "partial physical extent"
                    covered |= extent
                    yield aid, start, count
            for c in sorted(selected - covered):
                yield aid, c, 1

    def _get(self, id: int) -> Alloc:
        if id not in self.allocs:
            raise KeyError(f"no allocation {id}")
        return self.allocs[id]

    def alloc(self, tag: str, size: int, chunk: int | None = None, backed: bool = True) -> dict:
        """Round to whole chunks."""
        self._mutating()
        g = self.granularity
        chunk = -(-(chunk or size) // g) * g
        n = -(-size // chunk)
        handles = []
        try:
            for _ in range(n):
                handles.append(vmm.create(chunk, self.device) if backed else None)
        except Exception:
            for h in handles:
                if h is not None:
                    vmm.release(h)
            raise
        id, self.next_id = self.next_id, self.next_id + 1
        self.allocs[id] = Alloc(tag, n * chunk, chunk, handles)
        return {"id": id, "size": n * chunk, "chunk": chunk}

    def free(self, id: int) -> dict:
        self._get(id)
        runs = list(self._runs([(id, c) for c in range(len(self._get(id).handles))]))
        self._mutating()
        a = self.allocs.pop(id)
        for _, c, _ in runs:
            h = a.handles[c]
            if h is not None:
                vmm.release(h)
        return {}

    def export(self, id: int, indices: list[int] | None = None) -> tuple[dict, list[int]]:
        """FDs for the given chunks, or for every chunk that is not released (`indices=None`)."""
        a = self._get(id)
        indices = [i for i, h in enumerate(a.handles) if h is not None] if indices is None else indices
        reply, fds = self.export_batch([(id, c) for c in indices])
        return {**reply, "size": a.size, "chunk": a.chunk, "indices": list(indices)}, fds

    def export_batch(self, chunks: list) -> tuple[dict, list[int]]:
        runs = sorted(self._runs(chunks))
        if any(self._get(aid).handles[c] is None for aid, c, _ in runs):
            raise ValueError("batch contains released chunks")
        fds, entries = [], []
        try:
            for aid, c, count in runs:
                a = self._get(aid)
                fds.append(vmm.export_fd(a.handles[c]))
                entries.append(dict(id=aid, start=c, count=count, chunk=a.chunk, size=a.size))
        except Exception:
            for fd in fds:
                os.close(fd)
            raise
        return {"runs": entries}, fds

    def info(self, id: int) -> dict:
        a = self._get(id)
        return {"size": a.size, "chunk": a.chunk, "live": [i for i, h in enumerate(a.handles) if h is not None],
                "extents": sorted(a.extents.items())}

    def release_chunks(self, id: int, indices: list[int], progress_key: str | None = None) -> dict:
        return self.release_batch([(id, c) for c in indices], progress_key)

    def release_batch(self, chunks: list, progress_key: str | None = None) -> dict:
        runs = list(self._runs(chunks))
        self._mutating()
        for aid, c, count in runs:
            a = self._get(aid)
            if a.handles[c] is not None:
                vmm.release(a.handles[c])
                a.handles[c:c + count] = [None] * count
                a.extents.pop(c, None)
                if progress_key is not None:
                    self.meta[progress_key] = True
        return {}

    def prepare_move(self, pairs: list, progress_key: str) -> dict:
        """Build a complete ownership image while old serves; no ownership changes."""
        sources = self._batch([s for s, _ in pairs])
        targets = self._batch([d for _, d in pairs])
        assert {a for a, _ in sources}.isdisjoint(a for a, _ in targets), "overlapping move allocations"
        routes = dict(zip(sources, targets))
        runs = list(self._runs(sources))
        image = self.allocs.copy()
        for aid in {a for a, _ in sources + targets}:
            a = self._get(aid)
            image[aid] = replace(a, handles=a.handles.copy(), extents=a.extents.copy())
        for (aid, c), (bid, d) in zip(sources, targets):
            a, b = image[aid], image[bid]
            assert a.chunk == b.chunk, "incompatible remap chunks"
            assert a.handles[c] is not None and b.handles[d] is None, "remap ownership conflict"
            b.handles[d], a.handles[c] = a.handles[c], None
        for aid, c, count in runs:
            bid, d = routes[aid, c]
            assert all(routes[aid, c + i] == (bid, d + i) for i in range(count)), "split remap extent"
            image[aid].extents.pop(c, None)
            if count > 1:
                image[bid].extents[d] = count
        token, self.next_move = self.next_move, self.next_move + 1
        self.moves[token] = dict(image=image, before=self.allocs, revision=self.revision,
                                 progress_key=progress_key, committed=False)
        return {"token": token}

    def commit_move(self, token: int) -> dict:
        """O(1) ownership record flip under serve's lock; retry has no side effects."""
        move = self.moves[token]
        if not move["committed"]:
            assert move["revision"] == self.revision, "stale prepared ownership"
            self.allocs = move["image"]
            self.meta[move["progress_key"]] = True
            move["committed"] = True
            self.revision += 1
        return {"committed": True}

    def recreate_chunks(self, id: int, indices: list[int]) -> dict:
        self._batch([(id, c) for c in indices])
        self._mutating()
        a = self._get(id)
        for i in indices:
            if a.handles[i] is None:
                a.handles[i] = vmm.create(a.chunk, self.device)
        return {}

    def recreate_batch(self, chunks: list) -> tuple[dict, list[int]]:
        """One RPC creates and exports; one physical handle per contiguous hole."""
        pairs = sorted(self._batch(chunks))
        list(self._runs(pairs))
        self._mutating()
        i = 0
        while i < len(pairs):
            aid, start = pairs[i]
            a = self._get(aid)
            if a.handles[start] is not None:
                i += 1
                continue
            j = i + 1
            while (j < len(pairs) and pairs[j] == (aid, start + j - i)
                   and a.handles[start + j - i] is None):
                j += 1
            count = j - i
            handle = vmm.create(count * a.chunk, self.device)
            a.handles[start:start + count] = [handle] * count
            if count > 1:
                a.extents[start] = count
            i = j
        return self.export_batch(pairs)

    def reset(self) -> dict:
        """Free every allocation and forget all metadata (fallback when nothing can be reused)."""
        for id in list(self.allocs):
            self.free(id)
        self.meta.clear()
        return {}

    def put(self, key: str, value: object) -> dict:
        self.meta[key] = value
        return {}

    def publish_translation(self, records: list, descriptor: dict) -> dict:
        """Commit pool metadata under the handler lock, only for live target IDs."""
        for rec in records:
            a = self._get(rec[2])
            assert a.size == rec[1] and all(h is not None for h in a.handles), "target pool is not backed"
        self.meta.update({"pool/kv_cache": records, "kv_descriptor": descriptor, "pool/kv_cache_new": []})
        return {}

    def get(self, key: str) -> dict:
        if key not in self.meta:
            raise KeyError(f"no metadata {key!r}")
        return {"value": self.meta[key]}

    def version(self) -> dict:
        return {"translation_protocol": 1, "capabilities": ["publish_translation", "batch_extents_v1", "prepared_move_v1"]}

    def stats(self) -> dict:
        """Bytes of physical memory held per tag (released chunks excluded)."""
        held: dict[str, int] = {}
        for a in self.allocs.values():
            held[a.tag] = held.get(a.tag, 0) + a.chunk * sum(h is not None for h in a.handles)
        return {"bytes": held, "allocs": len(self.allocs)}

    def serve(self, conn: socket.socket) -> None:
        with conn:
            while True:
                try:
                    req, _ = recv_msg(conn)
                except ConnectionError:
                    return
                op = req.pop("op", None)
                fds: list[int] = []
                try:
                    if op not in {"alloc", "free", "export", "info", "release_chunks", "recreate_chunks", "reset", "put",
                                  "get", "stats", "publish_translation", "version", "export_batch", "recreate_batch",
                                  "release_batch", "prepare_move", "commit_move"}:
                        raise ValueError(f"unknown op {op!r}")
                    with self.lock:
                        reply = getattr(self, op)(**req)
                    if op in {"export", "export_batch", "recreate_batch"}:
                        reply, fds = reply
                    reply = {"ok": True, "nfds": len(fds), **reply}
                except Exception as e:  # report to the client; the keeper itself keeps running
                    reply, fds = {"error": f"{op}: {type(e).__name__}: {e}"}, []
                try:
                    send_msg(conn, reply, fds[:MAX_FDS])
                    for start in range(MAX_FDS, len(fds), MAX_FDS):
                        send_msg(conn, {"batch": start}, fds[start:start + MAX_FDS])
                finally:
                    for fd in fds:  # the receiver has its own copies now
                        os.close(fd)


def main() -> None:
    vmm.init()
    uuid = vmm.device_uuid(0)
    path = socket_path(uuid)
    ensure_socket_dir(os.path.dirname(path))
    if os.path.exists(path):
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if probe.connect_ex(path) == 0:
            sys.exit(f"a keeper is already serving {path}")
        os.unlink(path)  # stale socket of a dead keeper
    keeper = Keeper(0)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(path)
    server.listen()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    print(f"keeper ready: {path}", flush=True)
    try:
        while True:
            conn, _ = server.accept()
            threading.Thread(target=keeper.serve, args=(conn,), daemon=True).start()
    finally:
        os.unlink(path)


if __name__ == "__main__":
    main()
