#!/bin/bash
#SBATCH --job-name=poison-sample
#SBATCH --output=logs/sample_%j.out
#SBATCH --error=logs/sample_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00

# ── Adjust these to your cluster ──────────────────────────────────────────
# #SBATCH --partition=gpu
# #SBATCH --account=your_account

mkdir -p logs

source /home/sharifm/students/entelis/anaconda3/etc/profile.d/conda.sh
conda activate clean_poison

export PYTHONPATH="/home/sharifm/students/entelis/grad_matching/pylibs:$PYTHONPATH"

export HF_HOME=/home/sharifm/students/entelis/.cache/huggingface
export PIP_CACHE_DIR=/home/sharifm/students/entelis/.cache/pip

export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1


export HF_TOKEN="$HF_TOKEN"  # <-- set your real token
python sample.py
