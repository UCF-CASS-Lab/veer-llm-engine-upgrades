"""Private dashboard entry point. The SSH forward connects to a mode-0600 Unix socket."""
import asyncio
import json
import os
import signal
import sys
import time
from pathlib import Path
from aiohttp import web

JOB, SOCKET = sys.argv[1:]
assert JOB.isdecimal()
OUT = Path("results") / ("veer-demo-" + JOB)
STATIC = Path(__file__).resolve().parent

def state():
    try:
        data = json.loads((OUT / "state.json").read_text())
    except FileNotFoundError:
        return dict(stage="Waiting for allocation", ready=False, job=JOB, history=[], events=[])
    if time.time() - data["time"] > 10:
        data.update(stage="Session offline", ready=False, version=None, rate=None, ttft=None, tbt=None)
    return data

async def index(request):
    return web.FileResponse(STATIC / "index.html")

async def status(request):
    return web.json_response({**state(), "project": "veer-llm-engine-upgrades"}, headers={"Cache-Control": "no-store"})

async def upgrade(request):
    if request.headers.get("Origin") != "http://" + request.host or request.headers.get("X-Veer-Action") != "upgrade":
        raise web.HTTPForbidden()
    if not state().get("ready"):
        raise web.HTTPConflict(text="The source engine is not ready to upgrade.")
    try:
        (OUT / "upgrade.request").touch(exist_ok=False, mode=0o600)
    except FileExistsError:
        raise web.HTTPConflict(text="The upgrade has already been requested.")
    return web.json_response({"accepted": True}, status=202)

@web.middleware
async def local_only(request, handler):
    if request.host.split(":")[0] not in {"localhost", "127.0.0.1"}:
        raise web.HTTPForbidden()
    return await handler(request)

app = web.Application(middlewares=[local_only])
app.add_routes([web.get("/", index), web.get("/state", status), web.post("/upgrade", upgrade)])
async def lifetime(app):
    async def watch():
        path = OUT / "state.json"
        while True:
            await asyncio.sleep(15)
            if path.exists() and time.time() - path.stat().st_mtime > 90:
                # Release the local forwarded port after Slurm reclaims the job.
                os.kill(os.getpid(), signal.SIGTERM)
                return
    watcher = asyncio.create_task(watch())
    yield
    watcher.cancel()
    await asyncio.gather(watcher, return_exceptions=True)

app.cleanup_ctx.append(lifetime)
os.umask(0o077)
web.run_app(app, path=SOCKET, print=None, access_log=None)
