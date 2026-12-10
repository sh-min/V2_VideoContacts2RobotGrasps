"""Regression tests for collision- and slew-preserving post-filtering."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from video_grasps.stage01_retarget.safe_trajectory import safe_filtered_controls


class SafeTrajectoryTests(unittest.TestCase):
    def test_preserves_entire_preferred_path_when_feasible(self):
        raw = np.zeros((3, 2))
        preferred = np.array([[.07, .02], [.11, -.13], [.13, -.2]])
        final, fractions = safe_filtered_controls(raw, preferred, [[-1., 1.]] * 2, [1., .5], [.3, .2], lambda q: True)
        assert_array_equal(final, preferred)
        assert_array_equal(fractions, np.ones(3))

    def test_future_raw_fallback_can_require_changing_an_earlier_safe_pose(self):
        raw = np.array([[0.], [.1], [.2], [.3]])
        preferred = np.array([[-.1], [0.], [.1], [.2]])
        # All desired poses are reachable. For this *static* collision
        # predicate only the final target, not its raw fallback, must collide.
        # Encode time-independent phase as a second controlled coordinate.
        phase = np.arange(len(raw), dtype=float)
        raw = np.column_stack([raw, phase])
        preferred = np.column_stack([preferred, phase])

        def clear(q):
            return q[1] < 2.9 or q[0] >= .299

        final, fraction = safe_filtered_controls(raw, preferred, [[-1., 1.], [0., 3.]], [1., 10.], [.1] * 3, clear)
        self.assertTrue(all(clear(q) for q in final))
        self.assertTrue(np.all(np.abs(np.diff(final[:, 0])) <= .1 + 1e-12))
        assert_allclose(final, raw)
        assert_array_equal(fraction, np.zeros(4))

    def test_nonconvex_candidates_receive_independent_collision_checks(self):
        raw = [[0.], [0.], [0.]]
        preferred = [[0.], [1.], [0.]]
        # Only .75 and 0 are safe; the clear .75 lies beyond an unsafe
        # midpoint. A monotone search in interpolation weight would miss it.
        final, fractions = safe_filtered_controls(raw, preferred, [[0., 1.]], [2.], [.5, .5],
                                                  lambda q: q[0] == 0. or np.isclose(q[0], .75))
        assert_allclose(final[:, 0], [0., .75, 0.])
        assert_allclose(fractions, [1., .75, 1.])

    def test_irregular_frame_intervals_and_position_bounds(self):
        raw = [[0.], [0.], [0.]]
        preferred = [[0.], [.4], [4.]]
        final, _ = safe_filtered_controls(raw, preferred, [[-1., 1.]], [1.], [.1, 1.], lambda q: True)
        self.assertTrue(np.all((final >= -1.) & (final <= 1.)))
        assert_allclose(final[:, 0], [0., .1, 1.])

    def test_singular_frame_and_invalid_fallback(self):
        final, fractions = safe_filtered_controls([[0.]], [[.9]], [[0., 1.]], [1.], [], lambda q: q[0] == 0.)
        assert_array_equal(final, [[0.]])
        assert_array_equal(fractions, [0.])
        with self.assertRaisesRegex(ValueError, 'colliding'):
            safe_filtered_controls([[0.]], [[.9]], [[0., 1.]], [1.], [], lambda q: q[0] > .5)
        with self.assertRaisesRegex(ValueError, 'slew'):
            safe_filtered_controls([[0.], [1.]], [[0.], [0.]], [[0., 1.]], [1.], [.1], lambda q: True)


if __name__ == '__main__':
    unittest.main()
