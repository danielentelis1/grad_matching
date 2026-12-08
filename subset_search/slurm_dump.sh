#!/bin/bash
#SBATCH --account=cycle4_tau_sharif_prj
#SBATCH --partition=cpu
#SBATCH --qos=owner_850
#SBATCH --job-name=subset-dump
#SBATCH --output=/shared/cycle4_tau_sharif_prj/users/entelis/grad_matching/subset_search/logs/dump_%j.out
#SBATCH --error=/shared/cycle4_tau_sharif_prj/users/entelis/grad_matching/subset_search/logs/dump_%j.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
set -e
cd /shared/cycle4_tau_sharif_prj/users/entelis/grad_matching/subset_search
source /shared/cycle4_tau_sharif_prj/users/entelis/anaconda3/etc/profile.d/conda.sh
conda activate clean_poison
export PYTHONUNBUFFERED=1 HF_HOME=/shared/cycle4_tau_sharif_prj/users/entelis/.cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
/shared/cycle4_tau_sharif_prj/users/entelis/anaconda3/envs/clean_poison/bin/python -u dump_train.py "${1:-0}"
echo "EXIT=$?"
