#!/usr/bin/env bash
# Run from any directory, with the V2 interpreter and no shell activation required.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export CGR_MODEL_DIR="$PWD/models"
if [[ ! -x .venv/bin/python ]]; then
    echo "Missing $PWD/.venv/bin/python. See README.md." >&2
    exit 1
fi
if [[ ${1:-} == contact_position ]]; then
    shift
    exec .venv/bin/python -B -m video_grasps.contact_position "$@"
fi
if [[ ${1:-} == hull_abcd ]]; then
    shift
    exec .venv/bin/python -B -m video_grasps.hull_abcd "$@"
fi
if [[ ${1:-} == dot_stage1 ]]; then
    shift
    exec .venv/bin/python -m video_grasps.dot_stage1 "$@"
fi
if [[ ${1:-} == init_abc ]]; then
    shift
    exec .venv/bin/python -m video_grasps.initialization "$@"
fi
if [[ ${1:-} =~ ^(torque|full|ablation|physics|attention|recovery|recovery_batch|surface_batch|experiments)$ ]]; then
    module=$1
    shift
    exec .venv/bin/python -m "video_grasps.compare.$module" "$@"
fi
if [[ ${1:-} == plan || ${1:-} == run ]]; then
    mode=$1
    shift
else
    mode=run
fi
exec .venv/bin/python -m video_grasps.compare "$mode" "$@"
