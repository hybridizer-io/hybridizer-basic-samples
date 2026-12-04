#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export BLOCKS=${BLOCKS:-304} THREADS=${THREADS:-256}
case "${1:-quick}" in
  quick)
    export SIZES=${SIZES:-33554432} REPS=${REPS:-3} WARMUPS=${WARMUPS:-2}
    bash bench.sh run
    ;;
  long|measure)
    export SIZES=${SIZES:-1100000000} REPS=${REPS:-1} WARMUPS=${WARMUPS:-1}
    if [[ $1 == measure ]]; then export REPS=5 WARMUPS=2; fi
    bash bench.sh run
    if [[ $1 == measure ]]; then
      bash profile-cupti.sh
      python3 summary-kernels.py results
    fi
    ;;
  *)
    echo 'Usage: bash demo.sh [quick|long|measure]' >&2
    exit 2
    ;;
esac
