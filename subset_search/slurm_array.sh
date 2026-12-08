#!/bin/bash
#SBATCH --account=cycle4_tau_sharif_prj
#SBATCH --partition=power-gpu
#SBATCH --qos=owner_850
#SBATCH --job-name=subset-search
#SBATCH --output=/shared/cycle4_tau_sharif_prj/users/entelis/grad_matching/subset_search/logs/run_%A_%a.out
#SBATCH --error=/shared/cycle4_tau_sharif_prj/users/entelis/grad_matching/subset_search/logs/run_%A_%a.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-399%4

set -e
cd /shared/cycle4_tau_sharif_prj/users/entelis/grad_matching/subset_search

source /shared/cycle4_tau_sharif_prj/users/entelis/anaconda3/etc/profile.d/conda.sh
conda activate clean_poison

export PYTHONPATH="/shared/cycle4_tau_sharif_prj/users/entelis/grad_matching/pylibs:$PYTHONPATH"
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/entelis/.cache/huggingface
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
# From the lab's working map.slurm: robust allocator + deterministic cuBLAS.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUBLAS_WORKSPACE_CONFIG=:4096:8

PY=/shared/cycle4_tau_sharif_prj/users/entelis/anaconda3/envs/clean_poison/bin/python

# Each array task trains+tests exactly one subset and writes results/subset_<id>.json.
# Idempotent: re-running skips finished subsets, so preemption on killable is safe.
$PY -u run_subset.py "$SLURM_ARRAY_TASK_ID"
echo "EXIT=$?"
