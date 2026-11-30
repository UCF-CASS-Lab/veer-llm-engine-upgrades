"""Simulator versions: what differs between them lives in their module (step-time model terms, KV bytes per token),
and each is calibrated and validated only on its own runs. DeepSeek-V4-Flash has one version per workload
(dsv4-sharegpt, dsv4-openr1, dsv4-openswe); Qwen3-30B-A3B-FP8 one for its three (moe30-*), and on vLLM 0.28 -> 0.29 one per workload (moe28-sharegpt,
moe28-openr1). A calibration names its
version by its `platform`."""

import importlib

VERSIONS = {"dsv4-sharegpt": "dsv4_sharegpt", "dsv4-openr1": "dsv4_openr1", "dsv4-openswe": "dsv4_openswe", "moe30": "moe30",
            "moe28-sharegpt": "moe28_sharegpt", "moe28-openr1": "moe28_openr1", "moe28-openswe": "moe28_openswe",
            "moe30tp4-sharegpt": "moe30tp4_sharegpt", "moe30tp4-openr1": "moe30tp4_openr1",
            "moe30tp4-openswe": "moe30tp4_openswe"}


def version(platform: str):
    """The module of a calibration platform name: an exact version (dsv4-openr1), else its model's (moe30-openr1)."""
    name = VERSIONS.get(platform) or VERSIONS.get(platform.split("-")[0])
    assert name, f"no simulator version for {platform!r} (have {sorted(VERSIONS)})"
    return importlib.import_module(f"sim.platforms.{name}")
