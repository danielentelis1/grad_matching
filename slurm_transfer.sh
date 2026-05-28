#!/bin/bash
#SBATCH --job-name=gemma4b-transfer
#SBATCH --output=logs/gemma4b_transfer_%j.out
#SBATCH --error=logs/gemma4b_transfer_%j.err
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --time=03:00:00

mkdir -p logs

source /home/sharifm/students/entelis/anaconda3/etc/profile.d/conda.sh
conda activate clean_poison

export PYTHONPATH="/home/sharifm/students/entelis/grad_matching/pylibs:$PYTHONPATH"
export HF_HOME=/home/sharifm/students/entelis/$HF_TOKEN
export PYTHONUNBUFFERED=1
export HF_TOKEN="$HF_TOKEN"  # <-- set your real token


echo "=== Gemma-3-4B transferability test  |  $(date) ==="
echo "Node: $(hostname)  |  GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"

python test_transferability.py

echo "=== Done  |  $(date) ==="
