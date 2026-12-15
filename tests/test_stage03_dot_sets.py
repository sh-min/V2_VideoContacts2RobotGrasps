"""Only statics and synthetic mesh data. No lift or network model needed."""
import unittest
import numpy as np
from video_grasps.stage03_surface_targets.dot_sets import Support, choose, screen, separate


def support():
    return Support(np.zeros(3),np.array([0.,0.,1.1772]),.05,.8,.05,5.)


def cloud(points, normals, slot):
    q = np.asarray(points, dtype=float)
    n = np.asarray(normals, dtype=float)
    k = len(q)
    return dict(point=q, normal=n, center=q+.004*n, slot=np.array(slot),
                frame=np.arange(k), quality=np.ones(k), reason=np.full(k,'ok',dtype='U8'))


class DotTests(unittest.TestCase):
    def test_gravity_and_torque_separate_same_side_from_pinch(self):
        p = np.array([[-.03,0.,0.],[.03,0.,0.]])
        n = p/.03
        ok = support().solve(p,n)
        self.assertTrue(ok['balanced'])
        np.testing.assert_allclose(np.sum(ok['forces_object_n'],axis=0),support().weight_up,atol=1.e-8)
        self.assertFalse(support().solve(p,np.array([n[0],n[0]]))['balanced'])
        self.assertFalse(support().solve(p+[0.,.03,0.],n)['balanced'])

    def test_preserves_anatomical_slots_and_changes_imbalanced_prior(self):
        data = cloud([[-.03,0,0],[-.03,.02,0],[.03,0,0]],
                     [[-1.,0,0],[-1.,0,0],[1.,0,0]],[1,0,0])
        first = data['point'][[1,0]]
        selection, report = choose(data, 2, .004, support(), anchors=first)
        self.assertTrue(report['support']['balanced'])
        np.testing.assert_array_equal(selection,[2,0])
        np.testing.assert_array_equal(data['slot'][selection],[0,1])
        data['reason'][2] = 'hull'
        selection, report = choose(data, 2,.004,support(),anchors=first)
        np.testing.assert_array_equal(selection,[1,0])
        self.assertFalse(report['support']['balanced'])

    def test_missing_or_overlapping_is_never_synthesized(self):
        data = cloud([[0.,0.,0.],[.006,0.,0.]],[[0.,0.,1.]]*2,[0,1])
        self.assertEqual(choose(data, 2,.004,support())[1]['status'],'overlap')
        self.assertEqual(choose(data, 3,.004,support())[1]['status'],'missing_site')
        self.assertFalse(separate(np.zeros((2,3)),np.eye(3)[:2],.004))

    def test_two_to_five_slots(self):
        for k in range(2,6):
            a = np.arange(k)*2*np.pi/k
            normals = np.stack([np.cos(a),np.sin(a),np.zeros(k)],axis=1)
            data = cloud(.03*normals,normals,list(reversed(range(k))))
            result, info = choose(data,k,.004,support())
            self.assertTrue(info['support']['balanced'])
            np.testing.assert_array_equal(data['slot'][result],np.arange(k))

    def test_witness_and_zero_normal(self):
        data = cloud([[0.,0.,0.]],[[0.,0.,0.]],[0])
        data.update(bary=np.array([[1.,0.,0.]]),tri=np.array([0]))
        mesh = np.array([[0.,0.,0.],[.1,0,0],[0,.1,0]])
        faces = np.array([[0,1,2]])
        self.assertEqual(screen(data,mesh,faces,None)['reason'][0],'normal')
        data['point'][0,2] += .1
        with self.assertRaises(ValueError):
            screen(data,mesh,faces,None)
