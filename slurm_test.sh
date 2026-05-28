#!/bin/bash
#SBATCH --job-name=poison-test
#SBATCH --output=logs/test_%j.out
#SBATCH --error=logs/test_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00

mkdir -p logs

source /home/sharifm/students/entelis/anaconda3/etc/profile.d/conda.sh
conda activate clean_poison

export PYTHONPATH="/home/sharifm/students/entelis/grad_matching/pylibs:$PYTHONPATH"
export HF_HOME=/home/sharifm/students/entelis/.cache/huggingface
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

python test_ft.py