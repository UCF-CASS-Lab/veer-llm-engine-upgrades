"""Client side of the keeper: a connection, VA mappings of keeper memory, and `KeeperPool`.

Runs in a release env (needs torch). `KeeperPool` routes PyTorch allocations made inside it to keeper
memory, through the C++ shim in `csrc/alloc_shim.cpp` installed as a `torch.cuda.MemPool`:
- role "fresh": every malloc becomes a keeper allocation, mapped read-write;
- role "attach": every malloc only reserves addresses backed by one scratch chunk aliased across the
  range (vLLM's zero-fill and warm-up writes land there); `activate()` later maps the keeper allocation
  with the same index under the same addresses, so captured CUDA graphs stay valid;
- role "attach-translate": owns new keeper allocations, unbacked and scratch-mapped for KV; other
  buffers are backed immediately. Publishes pool/<tag>_new until the switch commits.
"""

import os
import socket
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

from veer import vmm
from veer.keeper import recv_msg, send_msg, socket_path

SCRATCH_CHUNK = 64 << 20  # one physical chunk per process backs every attach-role range before activation
_scratch: dict[int, object] = {}  # size -> handle; cuMemMap cannot map part of a handle, so a range's
                                  # last piece, if shorter than SCRATCH_CHUNK, needs its own small handle


class Keeper:
    """Connection to this device's keeper. `call(op, **args)` returns the reply; errors raise."""

    def __init__(self, device: int = 0):
        vmm.init()
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(socket_path(vmm.device_uuid(device)))

    def call(self, op: str, **args) -> dict:
        reply, fds = self._call(op, **args)
        assert not fds, f"{op} returned unexpected fds"
        return reply

    def _call(self, op: str, **args) -> tuple[dict, list[int]]:
        send_msg(self.sock, {"op": op, **args})
        reply, fds = recv_msg(self.sock)
        try:
            while len(fds) < reply.get("nfds", 0):  # large exports come in batches (SCM_RIGHTS limit)
                batch, more = recv_msg(self.sock)
                start = len(fds)
                fds += more
                assert batch.get("batch") == start and more, "invalid descriptor batch"
            assert len(fds) == reply.get("nfds", 0), "wrong descriptor count"
            if "error" in reply:
                raise RuntimeError(f"keeper: {reply['error']}")
        except Exception:
            for fd in fds:
                os.close(fd)
            raise
        return reply, fds

    def export(self, id: int, indices: list[int] | None = None) -> tuple[dict, list[int]]:
        """FDs for the chunks of allocation `id`. The caller must close them (leaked FDs pin memory)."""
        return self._call("export", id=id, indices=indices)

    def batch(self, op: str, chunks: list) -> tuple[dict, list[int]]:
        return self._call(op, chunks=chunks)


@dataclass
class Mapping:
    """A reserved VA range whose pieces are mapped to keeper chunks or to a scratch chunk."""

    va: int
    size: int
    device: int
    read_only: bool = False
    pieces: dict[int, tuple[int, object, bool]] = field(default_factory=dict)  # offset -> (size, handle, owned)

    keeper_chunks: dict[int, tuple[int, int]] = field(default_factory=dict)

    @classmethod
    def reserve(cls, size: int, device: int, read_only: bool = False, chunk: int | None = None) -> "Mapping":
        """Round like the keeper does: up to the granularity, then to a multiple of `chunk` if given."""
        g = vmm.granularity(device)
        unit = -(-(chunk or g) // g) * g
        size = -(-size // unit) * unit
        return cls(vmm.reserve(size, g), size, device, read_only)

    def _map(self, offset: int, size: int, handle, owned: bool) -> None:
        assert offset not in self.pieces and offset + size <= self.size, f"bad piece {offset}+{size}"
        vmm.map(self.va + offset, size, handle, self.device, self.read_only)
        self.pieces[offset] = (size, handle, owned)

    def map_keeper(self, keeper: Keeper, id: int, indices: list[int] | None = None, replace: bool = False) -> None:
        """Map chunks of keeper allocation `id` (all live ones by default); `replace` first unmaps whatever
        (scratch) is mapped at those offsets, so the addresses never change."""
        info, fds = keeper.export(id, indices)
        try:
            assert info["size"] == self.size, f"keeper allocation {id} is {info['size']} B, mapping is {self.size} B"
            runs = info.get("runs", [dict(id=id, start=i, count=1, chunk=info["chunk"])
                                     for i in info["indices"]])
            assert len(runs) == len(fds), "wrong extent descriptor count"
            for run, fd in zip(runs, fds):
                self.map_run(run, fd, replace=replace)
        finally:
            for fd in fds:
                os.close(fd)

    def map_run(self, run: dict, fd: int, *, replace: bool = True, target: tuple | None = None) -> dict:
        """Import/map one physical extent with one cuMemMap, preserving logical chunks."""
        aid, start = target or (run["id"], run["start"])
        chunk, count = run["chunk"], run["count"]
        offset, size = start * chunk, count * chunk
        begin = time.monotonic()
        handle = vmm.import_fd(fd)
        imported = time.monotonic()
        try:
            if replace:
                offsets = {o for o in self.pieces if offset <= o < offset + size}
                offsets.update(o for o in self.keeper_chunks if offset <= o < offset + size)
                self.unmap(offsets)
            self._map(offset, size, handle, owned=True)
        except Exception:
            vmm.release(handle)
            raise
        self.keeper_chunks.update({(start + i) * chunk: (aid, start + i) for i in range(count)})
        return {"import_s": imported - begin, "map_s": time.monotonic() - imported}

    def set_access(self, read_only: bool) -> None:
        """One cuMemSetAccess per contiguous VA range, without unmap/import."""
        ranges = []
        for offset, (size, _, _) in sorted(self.pieces.items()):
            if ranges and ranges[-1][1] == offset:
                ranges[-1][1] += size
            else:
                ranges.append([offset, offset + size])
        for start, end in ranges:
            vmm.set_access(self.va + start, end - start, self.device, read_only)
        self.read_only = read_only

    def map_scratch(self, chunk: int = SCRATCH_CHUNK, offsets: list[int] | None = None) -> None:
        """Alias a process-wide scratch chunk over the whole range (or the pieces at `offsets`), in pieces
        of `chunk` bytes - the keeper chunk size, so a live chunk can later replace exactly one piece."""
        for offset in range(0, self.size, chunk) if offsets is None else offsets:
            size = min(chunk, self.size - offset)
            if size not in _scratch:
                _scratch[size] = vmm.create(size, self.device)
            self._map(offset, size, _scratch[size], owned=False)

    def unmap(self, offsets: list[int] | None = None) -> None:
        from bisect import bisect_left
        keys = sorted(self.keeper_chunks)
        if offsets is None:
            starts = list(self.pieces)
        else:
            selected = set(offsets)
            ordered = sorted(selected)
            starts = []
            for start, (size, _, _) in self.pieces.items():
                covered = ordered[bisect_left(ordered, start):bisect_left(ordered, start + size)]
                if covered:
                    logical = keys[bisect_left(keys, start):bisect_left(keys, start + size)]
                    assert all(o in selected for o in logical), "partial mapped extent"
                    starts.append(start)
        ranges = []
        for offset in sorted(starts):
            size = self.pieces[offset][0]
            if ranges and ranges[-1][1] == offset:
                ranges[-1][1] += size
                ranges[-1][2].append(offset)
            else:
                ranges.append([offset, offset + size, [offset]])
        for start, end, members in ranges:
            vmm.unmap(self.va + start, end - start)
            for o in keys[bisect_left(keys, start):bisect_left(keys, end)]:
                del self.keeper_chunks[o]
            for offset in members:
                size, handle, owned = self.pieces.pop(offset)
                if owned:
                    vmm.release(handle)  # drop our import; the keeper still owns the memory

    def close(self) -> None:
        self.unmap()
        vmm.free_address(self.va, self.size)


def tensor_at(va: int, nbytes: int) -> torch.Tensor:
    """A uint8 CUDA tensor viewing `nbytes` at device address `va` (no copy, not owned)."""

    class _View:
        __cuda_array_interface__ = {"shape": (nbytes,), "typestr": "|u1", "data": (va, False), "version": 3}

    return torch.as_tensor(_View(), device="cuda")


_shim = None
_pools: dict[int, "KeeperPool"] = {}  # va -> pool that allocated it, so frees find their pool
_active: list["KeeperPool"] = []  # innermost pool receives new allocations


def _load_shim():
    global _shim
    if _shim is None:
        from torch.utils.cpp_extension import load

        # torch builds with ninja, which lives in this env's bin (scripts/setup_env.sh); engines are started by
        # the env's python without activating the env, so that directory is not on PATH by itself
        os.environ["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}"
        src = Path(__file__).parent / "csrc/alloc_shim.cpp"
        mod = load("veer_alloc_shim", [str(src)], with_cuda=False)
        mod.set_callbacks(_malloc, _free)
        _shim = torch.cuda.memory.CUDAPluggableAllocator(mod.__file__, "veer_malloc", "veer_free")
    return _shim


def _malloc(size: int, device: int, stream: int) -> int:
    assert _active, "veer allocator called outside a KeeperPool"
    return _active[-1].malloc(size, device)


def _free(ptr: int, size: int, device: int, stream: int) -> None:
    _pools.pop(ptr).free(ptr)


class KeeperPool:
    """Context manager: PyTorch allocations inside it come from keeper memory (see module docstring).

    Records are `(index, size, id, va)` (fresh) or `(index, size, va[, "private"])` (attach), in allocation
    order; fresh publishes them under `pool/<tag>` on exit, and attach matches them by index in `activate()`.
    """

    def __init__(self, keeper: Keeper, tag: str, role: str, chunk: int | None = None,
                 scratch_sizes: set[int] | None = None):
        """`scratch_sizes`: in the attach role, only allocations of these (rounded) sizes go on scratch;
        others get private memory (buffers that are not KV but are allocated inside the kv_cache pool)."""
        assert role in ("fresh", "attach", "attach-translate"), role
        self.keeper, self.tag, self.role, self.chunk, self.scratch_sizes = keeper, tag, role, chunk, scratch_sizes
        self.records: list[tuple] = []
        self.mappings: dict[int, Mapping] = {}
        self.ids: dict[int, int] = {}  # va -> keeper allocation id
        self.pool = torch.cuda.MemPool(_load_shim().allocator())

    def __enter__(self) -> "KeeperPool":
        _active.append(self)
        self._ctx = torch.cuda.use_mem_pool(self.pool)
        self._ctx.__enter__()
        return self

    def __exit__(self, *exc) -> None:
        self._ctx.__exit__(*exc)
        _active.remove(self)
        if self.role in ("fresh", "attach-translate") and exc[0] is None:
            self.keeper.call("put", key=f"pool/{self.tag}" + ("_new" if self.role == "attach-translate" else ""), value=self.records)

    def malloc(self, size: int, device: int) -> int:
        vmm.use_primary_context(device)
        m = Mapping.reserve(size, device, chunk=self.chunk)  # same size in both roles, so activate matches
        owned = self.role in ("fresh", "attach-translate")
        if owned:
            backed = self.role == "fresh" or (self.scratch_sizes is not None and m.size not in self.scratch_sizes)
            a = self.keeper.call("alloc", tag=self.tag, size=m.size, chunk=self.chunk, backed=backed)
            self.records.append((len(self.records), m.size, a["id"], m.va))
            self.ids[m.va] = a["id"]
            if self.role == "attach-translate":
                self.keeper.call("put", key=f"pool/{self.tag}_new", value=self.records)
            if backed:
                m.map_keeper(self.keeper, a["id"])
            else:
                m.map_scratch(a["chunk"])
        elif self.scratch_sizes is not None and m.size not in self.scratch_sizes:
            # Not KV: releases before 0.29 allocate block tables and other buffers inside the kv_cache
            # pool. Private memory, so they never alias scratch; activation leaves them alone.
            m._map(0, m.size, vmm.create(m.size, device), owned=True)
            self.records.append((len(self.records), m.size, m.va, "private"))
        else:
            m.map_scratch(self.chunk or SCRATCH_CHUNK)
            self.records.append((len(self.records), m.size, m.va))
        self.mappings[m.va] = m
        _pools[m.va] = self
        return m.va

    def free(self, va: int) -> None:
        """PyTorch released a segment: its record goes in both roles (so fresh and attach records stay
        aligned), and in the fresh role the keeper allocation too (load-time temporaries would otherwise
        stay in keeper memory). Memory still in use at process exit is never freed here, so it outlives the
        process, by design."""
        self.mappings.pop(va).close()
        id = self.ids.pop(va, None)
        for rec in [r for r in self.records if (r[3] if len(r) == 4 and isinstance(r[3], int) else r[2]) == va]:
            self.records.remove(rec)  # none left if release_unused() already gave the memory back
            if self.role in ("fresh", "attach-translate") and id is not None:
                self.keeper.call("free", id=id)
        if self.role == "attach-translate":
            self.keeper.call("put", key=f"pool/{self.tag}_new", value=self.records)

    def release_unused(self) -> int:
        """Fresh role, after loading: give the keeper back the memory of segments that PyTorch still holds
        but no tensor uses (e.g. the first copy of a tied weight: 742 MiB on Qwen3-4B). PyTorch keeps a
        private pool's cached segments for as long as the pool lives; `empty_cache` does not release them,
        and plain vLLM would simply reuse them. Their addresses stay reserved but unmapped, so reusing such a
        block would fault instead of aliasing; nothing allocates in a weight pool after loading. Returns the
        bytes released."""
        assert self.role == "fresh", self.role
        freed = 0
        for seg in self.pool.snapshot():
            m = self.mappings.get(seg["address"])
            if seg["allocated_size"] == 0 and m is not None and m.pieces:
                m.unmap()
                (rec,) = [r for r in self.records if r[3] == m.va]
                self.records.remove(rec)
                self.keeper.call("free", id=self.ids.pop(m.va))
                freed += m.size
        return freed

    def deactivate(self, indices: set[int] | None = None) -> None:
        """Swap the live keeper chunks for scratch under the same addresses. For a frozen old engine, so
        that only one engine maps the live KV read-write; it must not run on this KV again."""
        for r in self.records:
            if indices is not None and r[0] not in indices:
                continue
            va = r[3] if len(r) == 4 and isinstance(r[3], int) else r[2]
            m = self.mappings[va]
            m.unmap()
            m.map_scratch(self.chunk or SCRATCH_CHUNK)

    def activate(self, indices: set[int] | None = None) -> None:
        """Attach role: swap scratch for the published keeper allocations, under the same addresses; only
        the allocations in `indices` (default: every one that is not private)."""
        assert self.role == "attach", "only an attach pool activates"
        live = self.keeper.call("get", key=f"pool/{self.tag}")["value"]
        assert len(live) == len(self.records), f"{self.tag}: {len(self.records)} allocations, keeper has {len(live)}"
        for rec, (j, live_size, id, _) in zip(self.records, live):
            i, size, va = rec[:3]
            if (indices is None and len(rec) > 3) or (indices is not None and i not in indices):
                continue
            assert len(rec) == 3, f"{self.tag}[{i}] is private memory but must be activated"
            assert i == j and size == live_size, f"{self.tag}[{i}]: size {size} != keeper {live_size}"
            self.mappings[va].map_keeper(self.keeper, id, replace=True)  # released chunks stay on scratch
            self.ids[va] = id

    def _only(self) -> tuple[Mapping, int]:
        """The pool's single allocation (the KV cache is one buffer) and its keeper id."""
        assert len(self.mappings) == 1, f"{self.tag}: expected one allocation, have {len(self.mappings)}"
        va, m = next(iter(self.mappings.items()))
        return m, self.ids[va]

    def allocation(self, id: int) -> Mapping:
        """Find any owned or activated allocation, including per-layer KV pools."""
        return self.mappings[next(va for va, aid in self.ids.items() if aid == id)]

    def release_chunks(self, indices: list[int], id: int | None = None) -> None:
        """Put these chunks on scratch here and let the keeper release them: the GPU memory is freed."""
        m, id = self._only() if id is None else (self.allocation(id), id)
        m.unmap([i * self.chunk for i in indices])
        m.map_scratch(self.chunk, [i * self.chunk for i in indices])
        self.keeper.call("release_chunks", id=id, indices=indices)

    def restore_chunks(self, indices: list[int], id: int | None = None, *, zero: bool = False) -> None:
        """Have the keeper recreate these chunks and map them over the scratch pieces (same addresses)."""
        m, id = self._only() if id is None else (self.allocation(id), id)
        self.keeper.call("recreate_chunks", id=id, indices=indices)
        m.map_keeper(self.keeper, id, indices, replace=True)

        if zero:
            for i in indices:
                tensor_at(m.va + i * self.chunk, min(self.chunk, m.size - i * self.chunk)).zero_()

    def restore_batch(self, chunks: list) -> dict:
        """Create/export once per wave; import/map once per physical run."""
        begin = time.monotonic()
        info, fds = self.keeper.batch("recreate_batch", chunks)
        imported = time.monotonic()
        import_s, map_s = imported - begin, 0.0
        try:
            assert len(info["runs"]) == len(fds), "wrong extent descriptor count"
            for run, fd in zip(info["runs"], fds):
                parts = self.allocation(run["id"]).map_run(run, fd)
                import_s += parts["import_s"]
                map_s += parts["map_s"]
        finally:
            for fd in fds:
                os.close(fd)
        return {"import_s": import_s, "map_s": map_s,
                "map_calls": len(fds)}

    def assert_backed(self) -> None:
        """Keeper residency alone does not prove these serving addresses are mapped."""
        for r in self.records:
            m, aid = self.mappings[r[3]], self.ids[r[3]]
            info = self.keeper.call("info", id=aid)
            expected = {i * info["chunk"]: (aid, i) for i in range(r[1] // info["chunk"])}
            assert m.keeper_chunks == expected, f"target allocation {aid} still has scratch or wrong mappings"
            assert set(info["live"]) == set(range(len(expected))), f"target allocation {aid} is not resident"
