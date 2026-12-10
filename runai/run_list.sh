#!/usr/bin/env bash
# Run every job in a list file, one after another, inside ONE Run:AI workload.
#   bash runai/run_list.sh jobs_pilot.txt
# Finished runs are skipped and interrupted runs resume, so after pre-emption
# simply submit the same workload again.
set -uo pipefail
LIST=${1:?usage: run_list.sh <jobs file>}
cd "$(dirname "$0")/.."
n=0; failed=0
while IFS= read -r line || [ -n "$line" ]; do
  [ -z "$line" ] && continue
  n=$((n+1)); echo "===== [$n] $line"
  # shellcheck disable=SC2086
  bash runai/job.sh $line || { echo "!!!!! job failed: $line"; failed=$((failed+1)); }
done < "$LIST"
echo "===== done: $n jobs, $failed failed"
