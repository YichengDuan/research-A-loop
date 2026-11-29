#!/bin/sh
# Collect a Phase 3 workload set on both GPUs (and the dual-GPU set in both device orders) through the
# scheduler. Usage: scripts/phase3_collect.sh dev|test
set -eu
set_name="$1"
A=GPU-4a0036d6-e688-1855-305d-d79937ae735c   # RTX A2000 Laptop (this workstation; see docs/phase3/data/snapshot.json)
B=GPU-50906442-4da9-44a7-4825-4f4f88288a00   # RTX 3070 Ti
C="-c examples/hw-probe/researchloop.yaml"
W=docs/phase3/workloads
O=docs/phase3/data/$set_name
mkdir -p "$O"
for g in $A $B; do
  uv run researchloop hw collect $C --gpu $g --workloads $W/$set_name-single.json --id "hw-$set_name-single-${g#GPU-}" \
    --out "$O/single-${g#GPU-}.json"
done
uv run researchloop hw collect $C --gpu $A --gpu $B --workloads $W/$set_name-dual.json --id "hw-$set_name-dual-AB" --out "$O/dual-AB.json"
uv run researchloop hw collect $C --gpu $B --gpu $A --workloads $W/$set_name-dual.json --id "hw-$set_name-dual-BA" --out "$O/dual-BA.json"
