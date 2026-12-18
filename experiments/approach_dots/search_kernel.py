"""Warp binding for the batched lift QP. Imported only for the CUDA search arm."""

from pathlib import Path

import warp as wp


@wp.func_native(Path(__file__).with_name("search_qp.cu").read_text())
def solve(
    A: wp.array3d(dtype=wp.float64),
    faces: wp.array2d(dtype=wp.float64),
    solution: wp.array2d(dtype=wp.float64),
    iterations: wp.array(dtype=int),
    slot: int,
    d: int,
    penalty: wp.float64,
    preload: wp.float64,
    required: wp.float64,
): ...


@wp.kernel(enable_backward=False)
def batch_solve(
    A: wp.array3d(dtype=wp.float64),
    faces: wp.array2d(dtype=wp.float64),
    solution: wp.array2d(dtype=wp.float64),
    iterations: wp.array(dtype=int),
    d: int,
    penalty: wp.float64,
    preload: wp.float64,
    required: wp.float64,
):
    solve(A, faces, solution, iterations, wp.tid(), d, penalty, preload, required)


def cuda_solve(matrix, faces, penalty, preload, required, device):
    count, _, d = matrix.shape
    with wp.ScopedDevice(device):
        if not wp.get_device().is_cuda:
            raise ValueError("CUDA required for the batched lift QP")
        solution = wp.empty((count, d), dtype=wp.float64)
        pivots = wp.zeros(count, dtype=int)
        wp.launch(
            batch_solve,
            dim=count,
            inputs=[
                wp.array(matrix, dtype=wp.float64),
                wp.array(faces, dtype=wp.float64),
                solution,
                pivots,
                d,
                penalty,
                preload,
                required,
            ],
        )
        return solution.numpy(), pivots.numpy()
