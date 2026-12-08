#!/bin/bash
#SBATCH --account=cycle4_tau_sharif_prj
#SBATCH --partition=power-gpu
#SBATCH --qos=owner_850
#SBATCH --job-name=poison-ft
#SBATCH --output=logs/ft_%j.out
#SBATCH --error=logs/ft_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00

mkdir -p logs

source /shared/cycle4_tau_sharif_prj/users/entelis/anaconda3/etc/profile.d/conda.sh
conda activate clean_poison

export PYTHONPATH="/shared/cycle4_tau_sharif_prj/users/entelis/grad_matching/pylibs:$PYTHONPATH"

export HF_HOME=/shared/cycle4_tau_sharif_prj/users/entelis/.cache/huggingface
export PIP_CACHE_DIR=/shared/cycle4_tau_sharif_prj/users/entelis/.cache/pip

export PYTHONUNBUFFERED=1


export HF_TOKEN="$HF_TOKEN"  # <-- set your real token

python poisen_ft.py
