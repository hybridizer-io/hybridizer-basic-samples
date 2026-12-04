#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:-run}
dotnet=${DOTNET:-dotnet}
export PATH="$HOME/.dotnet/tools:$PATH"
blocks=${BLOCKS:-112}
threads=${THREADS:-256}
reps=${REPS:-11}
warmups=${WARMUPS:-3}
read -ra sizes <<< "${SIZES:-65536 1048576 16777216}"
app="$PWD/managed/bin/Release/net8.0/MonteCarlo.dll"
export LD_LIBRARY_PATH="$PWD/native:${LD_LIBRARY_PATH:-}"
export LC_ALL=C
export DOTNET_CLI_UI_LANGUAGE=en-US

if [[ $mode == cpu ]]; then
    "$dotnet" build managed -c Release
    "$dotnet" "$app" cpu "${sizes[0]}" "$blocks" "$threads" "$reps" "$warmups"
    exit
fi
[[ $mode == run || $mode == profile ]] || { echo 'Usage: ./bench.sh [run|cpu|profile]' >&2; exit 2; }
nvcc=${NVCC:-nvcc}
version=${CUDA_VERSION:-$("$nvcc" --version | sed -nE 's/.*release ([0-9]+\.[0-9]+),.*/\1/p')}
[[ -n $version ]] || { echo 'Set CUDA_VERSION if nvcc does not report a toolkit version (for example, 12.6).' >&2; exit 2; }
arch=${CUDA_ARCH:-sm_86}
make -C native NVCC="$nvcc" CUDA_ARCH="$arch"
"$dotnet" build managed -c Release -p:EnableHybridizer=true -p:CUDAVersion="$version" -p:CudaArch="$arch" -p:NVCC="$nvcc" -p:HybridizerTool="${HYBRIDIZER_TOOL:-hybridizer}"
# CUDAImports 3.7.1 expects compact major/minor (for example 126), not 12.6.0.
runtime_version=$(printf '%s\n' "$version" | sed -nE 's/^([0-9]+)\.([0-9]+)(\.[0-9]+)?$/\1\2/p')
[[ -n $runtime_version ]] || { echo 'Unrecognized CUDA toolkit version; expected MAJOR.MINOR.' >&2; exit 2; }
printf '{ "CudaVersion": "%s" }\n' "$runtime_version" > "$(dirname "$app")/cuda.settings.json"
mkdir -p results
if [[ $mode == profile ]]; then
    nsys=${NSYS:-nsys}
    paths=${sizes[0]}
    for variant in native hybridizer; do
        base="results/trace-$variant-$paths"
        "$nsys" profile -t cuda -s none --force-overwrite=true -o "$base" \
            "$dotnet" "$app" "$variant" "$paths" "$blocks" "$threads" 7 3
        "$nsys" stats --report cuda_gpu_trace --format csv "$base.nsys-rep" \
            > "$base.csv"
    done
    exit
fi

{
    uname -smr
    command -v lscpu >/dev/null && lscpu || true
    nvidia-smi --query-gpu=name,driver_version,pci.bus_id --format=csv
    "$nvcc" --version
    "$dotnet" --version
} > results/environment.txt
: > results/host.csv
for n in "${!sizes[@]}"; do
    paths=${sizes[n]}
    # Rotate execution order so that the same GPU variant is not always first.
    case $((n%3)) in
        0) variants=(cpu hybridizer native);;
        1) variants=(native cpu hybridizer);;
        2) variants=(hybridizer native cpu);;
    esac
    for variant in "${variants[@]}"; do
        f="results/$variant-$paths.csv"
        "$dotnet" "$app" "$variant" "$paths" "$blocks" "$threads" "$reps" "$warmups" > "$f"
        if [[ ! -s results/host.csv ]]; then head -n 1 "$f" > results/host.csv; fi
        tail -n +2 "$f" >> results/host.csv
    done
done
if command -v python3 >/dev/null; then
    python3 summary.py results/host.csv | tee results/summary.txt
fi
