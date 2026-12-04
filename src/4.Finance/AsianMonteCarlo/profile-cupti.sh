#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cuda=${CUDA_HOME:-/usr/local/cuda}
export LD_LIBRARY_PATH="$PWD/native:$cuda/targets/x86_64-linux/lib:$cuda/extras/CUPTI/lib64:${LD_LIBRARY_PATH:-}"
g++ -std=c++17 -O2 -Wall -Wextra -fPIC -shared \
  -I"$cuda/include" native/cu_trace.cpp -L"$cuda/targets/x86_64-linux/lib" -lcupti -o native/libmctrace.so
dotnet=${DOTNET:-dotnet}
app="$PWD/managed/bin/Release/net8.0/MonteCarlo.dll"
read -ra sizes <<< "${SIZES:-65536 1048576 16777216}"
blocks=${BLOCKS:-112}
threads=${THREADS:-256}
mkdir -p results
for paths in "${sizes[@]}"; do
  for variant in native hybridizer; do
    MC_TRACE=1 "$dotnet" "$app" "$variant" "$paths" "$blocks" "$threads" 11 3 \
      > "results/profile-$variant-$paths.csv" 2> "results/kernel-$variant-$paths.tsv"
  done
done
