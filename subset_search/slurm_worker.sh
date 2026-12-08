#!/bin/bash
#SBATCH --account=cycle4_tau_sharif_prj
#SBATCH --partition=power-gpu
#SBATCH --qos=owner_850
#SBATCH --job-name=subset-wrk
#SBATCH --output=/shared/cycle4_tau_sharif_prj/users/entelis/grad_matching/subset_search/logs/worker_%j.out
#SBATCH --error=/shared/cycle4_tau_sharif_prj/users/entelis/grad_matching/subset_search/logs/worker_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=16:00:00

# Usage: sbatch slurm_worker.sh <shard> <nshards>
# Processes subset indices shard, shard+nshards, shard+2*nshards, ... < N_SUBSETS.
# run_subset.py skips any subset whose result already exists, so a preempted
# worker resumes cleanly on resubmit.
set -e
SHARD=$1
NSHARDS=$2
cd /shared/cycle4_tau_sharif_prj/users/entelis/grad_matching/subset_search

source /shared/cycle4_tau_sharif_prj/users/entelis/anaconda3/etc/profile.d/conda.sh
conda activate clean_poison

export PYTHONPATH="/shared/cycle4_tau_sharif_prj/users/entelis/grad_matching/pylibs:$PYTHONPATH"
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/entelis/.cache/huggingface
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUBLAS_WORKSPACE_CONFIG=:4096:8

PY=/shared/cycle4_tau_sharif_prj/users/entelis/anaconda3/envs/clean_poison/bin/python
N=$($PY -c "import exp_config as C;print(C.N_SUBSETS)")

echo "[worker shard=$SHARD/$NSHARDS] handling indices $SHARD,$((SHARD+NSHARDS)),... < $N"
for ((idx=SHARD; idx<N; idx+=NSHARDS)); do
    echo "[worker $SHARD] === subset $idx ==="
    $PY -u run_subset.py "$idx" || echo "[worker $SHARD] subset $idx FAILED (continuing)"
done
echo "[worker $SHARD] done. EXIT=$?"
