#!/bin/bash
#SBATCH --account=cycle4_tau_sharif_prj
#SBATCH --partition=power-gpu
#SBATCH --qos=owner_850
#SBATCH --job-name=poison-test
#SBATCH --output=/shared/cycle4_tau_sharif_prj/users/entelis/grad_matching/logs/test_%j.out
#SBATCH --error=/shared/cycle4_tau_sharif_prj/users/entelis/grad_matching/logs/test_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=00:30:00

cd /shared/cycle4_tau_sharif_prj/users/entelis/grad_matching

export TMPDIR=/tmp
export PYTHONPATH="/shared/cycle4_tau_sharif_prj/users/entelis/grad_matching/pylibs:$PYTHONPATH"
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/entelis/hf_cache
export PYTHONUNBUFFERED=1

/shared/cycle4_tau_sharif_prj/users/entelis/anaconda3/envs/clean_poison/bin/python -u test_ft.py 2>&1
RC=$?
if [ $RC -gt 128 ]; then
    echo "Killed by signal $((RC-128))"
elif [ $RC -ne 0 ]; then
    echo "Python exited with error code $RC — check the .err log"
fi
echo "EXIT=$RC"