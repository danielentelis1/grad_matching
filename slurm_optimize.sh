#!/bin/bash
#SBATCH --account=cycle4_tau_sharif_prj
#SBATCH --partition=power-gpu
#SBATCH --qos=owner_850
#SBATCH --job-name=poison-optimize
#SBATCH --output=logs/optimize_%j.out
#SBATCH --error=logs/optimize_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00

# ── Adjust these to your cluster ──────────────────────────────────────────
# #SBATCH --partition=gpu
# #SBATCH --account=your_account

mkdir -p logs

source /shared/cycle4_tau_sharif_prj/users/entelis/anaconda3/etc/profile.d/conda.sh
conda activate clean_poison

echo "Job started on $(hostname)" 
echo "GPU visible: $CUDA_VISIBLE_DEVICES"

PYTHONUNBUFFERED=1
export PYTHONPATH="/shared/cycle4_tau_sharif_prj/users/entelis/grad_matching/pylibs:$PYTHONPATH"

export HF_HOME=/shared/cycle4_tau_sharif_prj/users/entelis/.cache/huggingface
export PIP_CACHE_DIR=/shared/cycle4_tau_sharif_prj/users/entelis/.cache/pip

export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1


export HF_TOKEN="$HF_TOKEN"  # <-- set your real token

python -u optimize.py