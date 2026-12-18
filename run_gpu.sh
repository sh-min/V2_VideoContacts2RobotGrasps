#!/usr/bin/env bash
# Overlay only the two CUDA packages. The original .venv is read-only here.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL="${MUJOCO_GL:-egl}" CGR_MODEL_DIR="$PWD/models"
if [[ ${1:-} == direct-hand ]]; then
    shift
    exec .venv/bin/python -B -u -m experiments.direct_hand "$@"
fi
if [[ ${1:-} == surface-dots ]]; then
    shift
    exec .venv/bin/python -B -u -m experiments.surface_workspace "$@"
fi
if [[ ${1:-} == workspace-dots ]]; then
    shift
    exec .venv/bin/python -B -u -m experiments.workspace_dots "$@"
fi
if [[ ${1:-} == project-dots ]]; then
    shift
    exec .venv/bin/python -B -u -m experiments.projected_dots "$@"
fi
if [[ ${1:-} == reach-dots ]]; then
    shift
    exec .venv/bin/python -B -u -m experiments.reachable_dots "$@"
fi
if [[ ${1:-} == reach ]]; then
    shift
    exec .venv/bin/python -B -u -m experiments.dot_reachability "$@"
fi
if [[ ${1:-} == allocate ]]; then
    shift
    exec .venv/bin/python -B -u -m experiments.contact_allocation "$@"
fi
if [[ ${1:-} == pivot ]]; then
    shift
    exec .venv/bin/python -B -u -m experiments.dot_pivot "$@"
fi
if [[ ${1:-} == support ]]; then
    shift
    exec .venv/bin/python -B -u -m experiments.lift_support "$@"
fi
if [[ ${1:-} == contact ]]; then
    # Reuse J's fitted hand and its DOT recording for the failure-only CPU study.
    shift
    exec .venv/bin/python -B -u -m experiments.contact_tracking "$@"
fi
if [[ ${1:-} == ik ]]; then
    # J reuses the measured I trajectories. Native IK and replay need only the CPU environment.
    shift
    exec .venv/bin/python -B -u -m experiments.contact_ik "$@"
fi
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
if [[ ${1:-} == qp-limits ]]; then
    shift
    exec "$env_dir/bin/python" -B -u -m experiments.qp_limits "$@"
fi
if [[ ${1:-} == physical-shortlist ]]; then
    shift
    exec "$env_dir/bin/python" -B -u -m experiments.physical_shortlist "$@"
fi
if [[ ${1:-} == approach-dots ]]; then
    shift
    exec "$env_dir/bin/python" -B -u -m experiments.approach_dots "$@"
fi
if [[ ${1:-} == lift-distance ]]; then
    shift
    exec "$env_dir/bin/python" -B -u -m experiments.lift_distance "$@"
fi
if [[ ${1:-} == priority-lift ]]; then
    shift
    exec "$env_dir/bin/python" -B -u -m experiments.priority_lift "$@"
fi
if [[ ${1:-} == rotation-control ]]; then
    shift
    exec "$env_dir/bin/python" -B -u -m experiments.rotation_control "$@"
fi
if [[ ${1:-} == settle-first ]]; then
    shift
    exec "$env_dir/bin/python" -B -u -m experiments.settle_first "$@"
fi
if [[ ${1:-} == dot-seating ]]; then
    shift
    exec "$env_dir/bin/python" -B -u -m experiments.dot_seating "$@"
fi
if [[ ${1:-} == online-force-parallel ]]; then
    shift
    exec "$env_dir/bin/python" -B -u -m experiments.parallel_force "$@"
fi
if [[ ${1:-} == online-force ]]; then
    shift
    exec "$env_dir/bin/python" -B -u -m experiments.online_force "$@"
fi
if [[ ${1:-} == surface-lift ]]; then
    shift
    exec "$env_dir/bin/python" -B -u -m experiments.surface_lift "$@"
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
