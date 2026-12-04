"""Keeper and VMM tests. Run in a release env, on one GPU given by UUID:

    CUDA_VISIBLE_DEVICES=<uuid> .venvs/vllm-<ver>/bin/python -m pytest -m gpu tests/test_keeper.py

The keeper runs from the tools env (.venv), which has no torch or vLLM. Memory is measured with NVML
(v2 `used`, which excludes the driver's reserve) as a delta on the whole device, so run on an idle GPU.
"""

import os
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

import pynvml as nv
import pytest
import torch

from veer import vmm
from veer.client import SCRATCH_CHUNK, Keeper, KeeperPool, Mapping, tensor_at

pytestmark = pytest.mark.gpu
ROOT = Path(__file__).resolve().parents[1]
MiB = 1 << 20


@pytest.fixture
def keeper(monkeypatch, request):
    assert os.environ.get("CUDA_VISIBLE_DEVICES"), "set CUDA_VISIBLE_DEVICES to one idle GPU's UUID"
    # short path: AF_UNIX socket paths are limited to 108 bytes, too short for pytest's tmp_path
    directory = tempfile.TemporaryDirectory(prefix="veer-")
    request.addfinalizer(directory.cleanup)
    monkeypatch.setenv("VEER_SOCKET_DIR", directory.name)
    torch.cuda.init()  # the primary context the client maps into
    before = used_mib()
    proc = subprocess.Popen([ROOT / ".venv/bin/python", "-m", "veer.keeper"], cwd=ROOT,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    line = proc.stdout.readline()
    assert "keeper ready" in line, f"keeper failed to start: {line}{proc.stdout.read()}"
    print(f"keeper idle: +{used_mib() - before} MiB (no CUDA context)")
    yield Keeper()
    proc.terminate()
    assert proc.wait(10) == 0, "keeper did not exit cleanly"


def used_mib() -> int:
    nv.nvmlInit()
    h = nv.nvmlDeviceGetHandleByUUID(vmm.device_uuid(0))
    torch.cuda.synchronize()
    torch.cuda.empty_cache()  # temporaries cached by PyTorch's default allocator are not ours
    time.sleep(0.2)
    return nv.nvmlDeviceGetMemoryInfo(h, nv.nvmlMemory_v2).used // MiB


def run_child(code: str) -> subprocess.CompletedProcess:
    """Run `code` in a fresh process of this env (same GPU and keeper socket)."""
    prelude = "import torch\nfrom veer.client import *\ntorch.cuda.init()\nk = Keeper()\n"
    return subprocess.run([sys.executable, "-c", prelude + textwrap.dedent(code)], cwd=ROOT,
                          capture_output=True, text=True, timeout=300)


PATTERN = "(torch.arange(32 << 20, device='cuda') % 251).to(torch.uint8)"


def test_write_exit_then_read_in_other_process(keeper):
    a = run_child(f"""
        with KeeperPool(k, "t", "fresh", chunk=24 << 20):  # 32 MiB rounds up to 2 chunks
            x = torch.empty(32 << 20, dtype=torch.uint8, device="cuda")
        x.copy_({PATTERN})
        torch.cuda.synchronize()
    """)
    assert a.returncode == 0, a.stderr
    assert keeper.call("stats")["bytes"] == {"t": 48 * MiB}  # held by the keeper after A exited

    b = run_child(f"""
        with KeeperPool(k, "t", "attach", chunk=24 << 20) as pool:
            y = torch.empty(32 << 20, dtype=torch.uint8, device="cuda")
        y.zero_()  # lands on scratch, must not reach the live memory
        pool.activate()
        assert torch.equal(y, {PATTERN}), "B does not see A's bytes"
        print("B OK")
    """)
    assert b.returncode == 0 and "B OK" in b.stdout, b.stderr


def test_read_only_mapping_faults_only_the_writer(keeper):
    a = keeper.call("alloc", tag="ro", size=2 * MiB)
    m = Mapping.reserve(a["size"], 0)
    m.map_keeper(keeper, a["id"])
    mine = tensor_at(m.va, a["size"])
    mine.fill_(42)
    torch.cuda.synchronize()

    child = run_child(f"""
        m = Mapping.reserve({a["size"]}, 0, read_only=True)
        m.map_keeper(k, {a["id"]})
        t = tensor_at(m.va, {a["size"]})
        assert bool((t == 42).all()), "read-only view lost the data"
        print("READ OK", flush=True)
        t.fill_(0)
        torch.cuda.synchronize()
        print("WRITE OK", flush=True)
    """)
    assert "READ OK" in child.stdout and "WRITE OK" not in child.stdout, child.stdout + child.stderr
    assert child.returncode != 0
    print("read-only writer failed with:", next(l for l in child.stderr.splitlines() if "CUDA error" in l))
    assert bool((mine == 42).all()), "the write leaked through the read-only mapping"
    assert keeper.call("stats")["bytes"] == {"ro": 2 * MiB}  # keeper unaffected
    m.close()


def test_scratch_aliasing_uses_one_chunk(keeper):
    pool = KeeperPool(keeper, "kv", "attach")
    with pool:
        torch.empty(16, device="cuda")  # first malloc creates the scratch chunk
    before = used_mib()
    with pool:
        big = torch.empty(4 << 30, dtype=torch.uint8, device="cuda")
    big.fill_(1)  # every page is writable (all alias the same scratch chunk)
    extra = used_mib() - before
    print(f"4 GiB attach range: +{extra} MiB physical")
    assert extra <= 2 * SCRATCH_CHUNK // MiB, f"4 GiB range used {extra} MiB, expected about one chunk"


def test_remap_keeps_address_and_captured_graph_sees_new_data(keeper):
    n = 8 << 20
    with KeeperPool(keeper, "g", "fresh"):
        live = torch.empty(n, dtype=torch.uint8, device="cuda")
    live.fill_(7)
    pool = KeeperPool(keeper, "g", "attach")
    with pool:
        x = torch.empty(n, dtype=torch.uint8, device="cuda")
    x.fill_(3)
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    out.copy_(x)  # warm-up outside capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out.copy_(x)
    graph.replay()
    assert bool((out == 3).all())

    addr = x.data_ptr()
    pool.activate()
    graph.replay()
    torch.cuda.synchronize()
    assert x.data_ptr() == addr
    assert bool((out == 7).all()), "captured graph still reads the old (scratch) memory"


def test_release_and_recreate_chunks(keeper):
    chunk, n = 64 * MiB, 16
    before = used_mib()
    a = keeper.call("alloc", tag="kv", size=n * chunk, chunk=chunk)
    m = Mapping.reserve(a["size"], 0)
    m.map_keeper(keeper, a["id"])
    full = used_mib()
    tail = list(range(n // 2, n))

    m.unmap([i * chunk for i in tail])  # importers must drop their handles too
    keeper.call("release_chunks", id=a["id"], indices=tail)
    released = used_mib()
    keeper.call("recreate_chunks", id=a["id"], indices=tail)
    m.map_keeper(keeper, a["id"], tail)
    restored = used_mib()
    print(f"alloc +{full - before} MiB, release -{full - released} MiB, recreate +{restored - released} MiB")

    half = n // 2 * chunk // MiB
    assert abs((full - before) - 2 * half) <= 16
    assert abs((full - released) - half) <= 16, "released chunks did not free memory"
    assert abs((restored - released) - half) <= 16, "recreated chunks did not come back"
    t = tensor_at(m.va, a["size"])
    t.fill_(5)  # the remapped tail is usable under the same address
    assert bool((t[-chunk:] == 5).all())
    m.close()
    keeper.call("free", id=a["id"])
    assert abs(used_mib() - before) <= 16, "free did not return the memory"


def test_export_more_fds_than_one_message(keeper):
    a = keeper.call("alloc", tag="many", size=600 * MiB, chunk=2 * MiB)  # 300 chunks > 250 FDs per message
    m = Mapping.reserve(a["size"], 0)
    m.map_keeper(keeper, a["id"])
    assert len(m.pieces) == 300
    tensor_at(m.va, a["size"]).fill_(1)
    torch.cuda.synchronize()
    m.close()
