#!/usr/bin/env bash
# Overlay only the two CUDA packages. The original .venv is read-only here.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL="${MUJOCO_GL:-egl}" CGR_MODEL_DIR="$PWD/models"
env_dir="${IROS_GPU_ENV:-$HOME/.cache/iros2027-gpu/venv}"
if [[ ! -x .venv/bin/python ]]; then
    echo "Missing .venv/bin/python. See README.md." >&2
    exit 1
fi
if [[ ${1:-} == setup ]]; then
    if [[ ! -e "$env_dir" ]]; then
        .venv/bin/python -m venv --without-pip "$env_dir"
    elif [[ ! -f "$env_dir/pyvenv.cfg" || "$env_dir" -ef .venv ]]; then
        echo "Choose a separate virtual environment in IROS_GPU_ENV" >&2
        exit 1
    fi
    base_site="$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
    gpu_site="$("$env_dir/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
    if [[ "$base_site" -ef "$gpu_site" ]]; then
        echo "Refusing to modify the CPU environment" >&2
        exit 1
    fi
    if command -v uv >/dev/null 2>&1; then
        uv pip install --python "$env_dir/bin/python" --no-deps mujoco-warp==0.0.2 warp-lang==1.11.0
    else
        .venv/bin/python -m pip --python "$env_dir/bin/python" install --no-deps mujoco-warp==0.0.2 warp-lang==1.11.0
    fi
    printf '%s\n' "$base_site" > "$gpu_site/iros2027-base.pth"
    "$env_dir/bin/python" -B -c 'import warp, mujoco_warp, mujoco; warp.init(); print("MuJoCo", mujoco.__version__, warp.get_device("cuda:0"))'
    exit
fi
if [[ ! -x "$env_dir/bin/python" ]]; then
    echo "Run bash run_gpu.sh setup first" >&2
    exit 1
fi
if [[ ${1:-} == mesh ]]; then
    shift
    exec "$env_dir/bin/python" -B -u -m video_grasps.gpu_lift.mesh_study "$@"
fi
if [[ ${1:-} == damping ]]; then
    shift
    exec "$env_dir/bin/python" -B -u -m video_grasps.gpu_lift frozen --hybrid --no-settle --hrdex-mass --force-qp --damping "$@"
fi
if [[ ${1:-} == preload ]]; then
    shift
    exec "$env_dir/bin/python" -B -u -m video_grasps.gpu_lift frozen --hybrid --no-settle --hrdex-mass --force-qp --preload "$@"
fi
if [[ ${1:-} == qp ]]; then
    shift
    exec "$env_dir/bin/python" -B -u -m video_grasps.gpu_lift frozen --hybrid --no-settle --hrdex-mass --force-qp "$@"
fi
if [[ ${1:-} == mass ]]; then
    shift
    exec "$env_dir/bin/python" -B -u -m video_grasps.gpu_lift frozen --hybrid --no-settle --hrdex-mass "$@"
fi
if [[ ${1:-} == timing ]]; then
    shift
    exec "$env_dir/bin/python" -B -u -m video_grasps.gpu_lift.tracking --timing "$@"
fi
if [[ ${1:-} == tracking ]]; then
    shift
    exec "$env_dir/bin/python" -B -u -m video_grasps.gpu_lift.tracking "$@"
fi
exec "$env_dir/bin/python" -B -u -m video_grasps.gpu_lift "$@"
