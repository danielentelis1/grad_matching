#!/bin/bash
# Overnight watch: track the 4 workers, resubmit any that die before finishing
# their shard (preemption on killable), and run report+value when all are done.
# Usage: bash monitor.sh <results_dir> <jid_shard0> <jid_shard1> <jid_shard2> <jid_shard3>
cd /shared/cycle4_tau_sharif_prj/users/entelis/grad_matching/subset_search
PY=/shared/cycle4_tau_sharif_prj/users/entelis/anaconda3/envs/clean_poison/bin/python
RESDIR=$1; shift
N=$($PY -c "import exp_config as C;print(C.N_SUBSETS)")
NSHARDS=4
declare -A SJOB
SJOB[0]=$1; SJOB[1]=$2; SJOB[2]=$3; SJOB[3]=$4
LOG=monitor_$(basename "$RESDIR").log
echo "$(date) monitor start: resdir=$RESDIR N=$N workers=$1,$2,$3,$4" | tee -a $LOG

shard_done() { local s=$1 c=0 idx; for ((idx=s; idx<N; idx+=NSHARDS)); do
  [ -f "$(printf "$RESDIR/subset_%04d.json" $idx)" ] && c=$((c+1)); done; echo $c; }
shard_total() { local s=$1 c=0 idx; for ((idx=s; idx<N; idx+=NSHARDS)); do c=$((c+1)); done; echo $c; }

for iter in $(seq 1 320); do
  done_total=$(ls $RESDIR/subset_*.json 2>/dev/null | wc -l)
  line="$(date +%H:%M:%S) iter=$iter done=$done_total/$N"
  for s in 0 1 2 3; do
    jid=${SJOB[$s]}; alive=$(squeue -h -j "$jid" 2>/dev/null | wc -l)
    sd=$(shard_done $s); st=$(shard_total $s)
    line="$line | s$s:${sd}/${st}$([ "$alive" = 0 ] && echo '(dead)')"
    if [ "$alive" = 0 ] && [ "$sd" -lt "$st" ]; then
      newjid=$(sbatch --parsable slurm_worker.sh $s $NSHARDS 2>/dev/null)
      [ -n "$newjid" ] && { SJOB[$s]=$newjid; echo "$(date) resubmitted shard $s ($jid)->$newjid [$sd/$st]" | tee -a $LOG; }
    fi
  done
  echo "$line" | tee -a $LOG
  if [ "$done_total" -ge "$N" ]; then echo "$(date) ALL DONE" | tee -a $LOG; break; fi
  sleep 180
done

echo "$(date) submitting report + value jobs..." | tee -a $LOG
sbatch slurm_report.sh | tee -a $LOG
sbatch slurm_value.sh  | tee -a $LOG
echo "$(date) monitor exit" | tee -a $LOG
