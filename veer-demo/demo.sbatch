#!/bin/bash
#SBATCH --account=juwang.ucf
#SBATCH --qos=juwang.ucf
#SBATCH --partition=hpg-b200
#SBATCH --gpus=b200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=180G
#SBATCH --time=00:30:00
#SBATCH --job-name=veer-upgrade-demo
#SBATCH --output=results/veer-demo-%j.log
set -eu
umask 077
export CUDA_HOME=/apps/compilers/cuda/13.0.2
export PATH="$CUDA_HOME/bin:$PWD/.tools/bin:/apps/python/3.12/bin:$PATH"
export XDG_CACHE_HOME="$PWD/.cache" HF_HOME="$PWD/.cache/hf" FLASHINFER_WORKSPACE_BASE="$PWD/.cache" MAX_JOBS=4 HF_HUB_OFFLINE=1
gpu=$(.venvs/vllm-0.30.0/bin/python -c 'import torch; assert torch.cuda.device_count() == 1 and "B200" in torch.cuda.get_device_name(); print(torch.cuda.get_device_properties(0).uuid)')
export VEER_DEMO_GPU="GPU-${gpu#GPU-}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec .venv/bin/python veer-demo/session.py
