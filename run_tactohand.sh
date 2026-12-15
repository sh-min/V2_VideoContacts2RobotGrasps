#!/usr/bin/env bash
# Keep the GPU inference environment out of the V2/MuJoCo interpreter.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL="${MUJOCO_GL:-egl}" CGR_MODEL_DIR="$PWD/models"
export TH_ENV="${TH_ENV:-$HOME/.local/share/iros2027/tactohand-venv}"
unset PYTHONPATH
if [[ ${1:-} == setup ]]; then
    exec .venv/bin/python -B -m video_grasps.tactohand.setup
fi
exec .venv/bin/python -B -m video_grasps.tactohand "$@"
