"""v0.22.1 seams shared with v0_30, except the graph factory callback."""

import contextlib

from .v0_30 import *  # noqa: F401,F403
from . import v0_30 as shared


def gate_startup(model_runner, turn) -> None:
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager

    capture = CudaGraphManager.capture
    shared.gate_startup(model_runner, turn)

    def capture_in_turns(self, create_forward_fn, *args, **kwargs):
        previous = None
        with contextlib.ExitStack() as one:
            def per_desc(desc):
                nonlocal previous
                if desc != previous:
                    one.close()
                    one.enter_context(turn(f"graph {desc.cg_mode.name} {desc.num_tokens}"))
                    previous = desc
                return create_forward_fn(desc)
            return capture(self, per_desc, *args, **kwargs)

    CudaGraphManager.capture = capture_in_turns
