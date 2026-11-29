#!/bin/sh
# Round 2 (hwm-3.1) collection through the scheduler, with per-workload host issue timing (probe 3.1).
# Usage: scripts/phase3_collect_r2.sh dev|test2
#   dev    the round-1 dev grid, re-measured (development data: host-model check, drift, training set)
#   test2  the round-2 confirmatory grid (collect only after PREREGISTRATION-2.md is committed)
set -eu
set_name="$1"
A=GPU-4a0036d6-e688-1855-305d-d79937ae735c   # RTX A2000 Laptop
B=GPU-50906442-4da9-44a7-4825-4f4f88288a00   # RTX 3070 Ti
C="-c examples/hw-probe/researchloop.yaml"
W=docs/phase3/workloads
O=docs/phase3/data/r2/$set_name
mkdir -p "$O"
for g in $A $B; do
  uv run researchloop hw collect $C --gpu $g --workloads $W/$set_name-single.json --id "hw-r2-$set_name-single-${g#GPU-}" \
    --host-timing --out "$O/single-${g#GPU-}.json"
done
uv run researchloop hw collect $C --gpu $A --gpu $B --workloads $W/$set_name-dual.json --id "hw-r2-$set_name-dual-AB" --host-timing --out "$O/dual-AB.json"
uv run researchloop hw collect $C --gpu $B --gpu $A --workloads $W/$set_name-dual.json --id "hw-r2-$set_name-dual-BA" --host-timing --out "$O/dual-BA.json"
