#!/bin/sh
# Copy an example into its own git repository: examples/setup_example.sh toy-cpu /tmp/toy-cpu
set -eu
src="$(cd "$(dirname "$0")" && pwd)/$1"; dest="$2"
mkdir -p "$dest" && cp -r "$src"/. "$dest"/
cd "$dest" && git init -q -b main && git add -A && git -c user.name=researchloop -c user.email=rl@localhost commit -q -m "example baseline"
echo "example ready at $dest — run: researchloop doctor -c $dest/researchloop.yaml && researchloop run -c $dest/researchloop.yaml"
