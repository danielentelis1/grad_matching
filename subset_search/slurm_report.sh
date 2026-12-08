#!/bin/bash
#SBATCH --account=cycle4_tau_sharif_prj
#SBATCH --partition=cpu
#SBATCH --qos=owner_850
#SBATCH --job-name=subset-report
#SBATCH --output=/shared/cycle4_tau_sharif_prj/users/entelis/grad_matching/subset_search/logs/report_%j.out
#SBATCH --error=/shared/cycle4_tau_sharif_prj/users/entelis/grad_matching/subset_search/logs/report_%j.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00

set -e
cd /shared/cycle4_tau_sharif_prj/users/entelis/grad_matching/subset_search
source /shared/cycle4_tau_sharif_prj/users/entelis/anaconda3/etc/profile.d/conda.sh
conda activate clean_poison
export PYTHONUNBUFFERED=1
PY=/shared/cycle4_tau_sharif_prj/users/entelis/anaconda3/envs/clean_poison/bin/python
$PY -u report.py
$PY -u aggregate.py --sort backdoor_success_rate
echo "EXIT=$?"
