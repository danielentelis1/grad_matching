#!/bin/bash
#SBATCH --account=cycle4_tau_sharif_prj
#SBATCH --partition=power-gpu
#SBATCH --qos=owner_850
#SBATCH --job-name=subset-pilot
#SBATCH --output=/shared/cycle4_tau_sharif_prj/users/entelis/grad_matching/subset_search/logs/pilot_%j.out
#SBATCH --error=/shared/cycle4_tau_sharif_prj/users/entelis/grad_matching/subset_search/logs/pilot_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00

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

# One subset end-to-end to validate the pipeline and sanity-check answers.
$PY -u run_subset.py "${1:-0}" --force
echo "EXIT=$?"
