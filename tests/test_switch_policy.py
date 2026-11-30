"""GPU-free: the router's staged release after a switch (switch policy) and its timeout."""

import asyncio

from veer.router import Router


def test_staged_release(tmp_path):
    async def run():
        r = Router({"log_dir": str(tmp_path)})
        r.hold()
        r.release(["a"], hold_s=5.0)
        await asyncio.sleep(0.01)
        assert r.resumed.is_set() and not r.admit.is_set() and not r.wave_done.is_set()
        r.wave.discard("a")  # what _stream does on the first token of a first-wave request
        r.wave_done.set()
        await asyncio.sleep(0.01)
        assert r.admit.is_set() and not r.wave

    asyncio.run(run())


def test_release_timeout(tmp_path):
    async def run():
        r = Router({"log_dir": str(tmp_path)})
        r.hold()
        r.release(["a"], hold_s=0.05)
        await asyncio.sleep(0.2)
        assert r.admit.is_set()  # admitted after hold_s even though "a" never produced a token

    asyncio.run(run())


def test_plain_release(tmp_path):
    async def run():
        r = Router({"log_dir": str(tmp_path)})
        r.hold()
        r.release()
        assert r.admit.is_set() and r.resumed.is_set()

    asyncio.run(run())
