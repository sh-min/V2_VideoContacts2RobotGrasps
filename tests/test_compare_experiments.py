"""Synthetic regression tests for the D_surface ablations. No HRDexDB trials."""
import csv
from dataclasses import replace
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco
import numpy as np
import trimesh

import test_compare_surface
from test_compare_surface import binding
from test_compare_recovery_batch import item, recorded
from test_stage03_dot_sets import support
from video_grasps.compare import decomposition, experiments as suite, recovery_batch, refine_sites
from video_grasps.compare.dots import measure_dots
from video_grasps.files import digest
from video_grasps.compare.placement import DotPlacement
from video_grasps.compare.inputs import Demo
from video_grasps.compare.prepare import MODELS
from video_grasps.compare.fit import make_scene
from video_grasps.compare.torque import prepare_motors
from video_grasps.compare.full import checkpoint, read
from video_grasps.stage05_lift import DotScene, measure_pad_contacts
from video_grasps.stage05_lift.contacts import collision_ids
from video_grasps.stage05_lift.episode import object_fingerprint
from video_grasps.stage06_robot_hand.measurements import _contacts, native_contact_layout


def template(path):
    path.write_text("""<mujoco><option cone="elliptic"/><asset>
      <mesh name="object_hull" vertex="0 0 0 .03 0 0 0 .03 0 0 0 .03"/></asset>
      <worldbody><geom name="support_surface" type="plane" size="1 1 .1"/>
      <body name="object"><freejoint name="object_free"/>
      <geom name="object_collision" type="mesh" mesh="object_hull" mass=".12"/>
      </body></worldbody><contact><pair geom1="object_collision" geom2="support_surface"
      condim="6" friction=".8 .8 .005 .0001 .0001"/></contact></mujoco>""")
    return mujoco.MjModel.from_xml_path(str(path))


def split_box():
    parts = []
    for x in [-.022, .022]:
        block = trimesh.creation.box(extents=(.016,.06,.06))
        parts.append((block.vertices + [x,0,0], np.asarray(block.faces)))
    return parts


class Experiments(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_coupled_soft_finger_budget_and_fixed_load(self):
        normals = np.array([[-1.,0.,0.],[1.,0.,0.]])
        points = .03*normals + [0., .005, 0.]
        s = support()
        self.assertFalse(s.solve(points,normals)['balanced'])
        soft = replace(s, torsion_m=.002).solve(points,normals)
        self.assertTrue(soft['balanced'])
        torque = np.asarray(soft['moments_object_nm'])
        force = np.asarray(soft['forces_object_n'])
        np.testing.assert_allclose((np.cross(points,force)+torque).sum(0), 0., atol=1.e-8)
        self.assertTrue(np.all((np.linalg.norm(force[:,1:],axis=1)/s.mu)**2
                               + (torque[:,0]/.002)**2 <= force[:,0]**2+1.e-8))
        self.assertFalse(s.solve(.03*normals,normals,fixed_normal_n=.1)['balanced'])
        self.assertTrue(s.solve(.03*normals,normals,fixed_normal_n=2.)['balanced'])
        with self.assertRaises(ValueError):
            s.solve(points,normals,fixed_normal_n=8.)

    def test_compound_clearance_native_and_probe_contact_with_second_part(self):
        xml = self.folder/'scene.xml'
        parts = split_box()
        model = decomposition.compound_scene(xml, template(xml), parts)
        scene = DotScene(xml, radius_m=.004, mass_kg=.035, force_limit_n=5., friction=[.8,.8], torsion_m=.002)
        pose = np.eye(4)
        pose[2,3] = .03
        placement = DotPlacement(xml, SimpleNamespace(pose=pose,vertices=np.vstack([p[0] for p in parts])))
        # The first center is in the gap, the second is inside the right block.
        gaps = placement._distances(np.array([[0.,0,0],[.028,0,0]]), placement._object)
        self.assertGreater(gaps[0], 0.)
        self.assertLess(gaps[1], 0.)
        def signature(m):
            return object_fingerprint(m,m.geom('object_collision').id,m.geom('support_surface').id)
        self.assertEqual(signature(scene.model), signature(model))
        model.geom_friction[model.geom('object_collision_1').id,0] *= .8
        self.assertNotEqual(signature(scene.model), signature(model))
        scene.reset(pose, [[.0335,0.,.03],[0.,0.,.15]])
        m, d = scene.model, scene.data
        d.qvel[m.joint('object_free').dofadr[0]+3] = .1
        mujoco.mj_forward(m,d)
        obj, table, tip = [m.geom(n).id for n in ('object_collision','support_surface','tip_0')]
        ids = collision_ids(m,obj)
        self.assertEqual(len(ids), 2)
        self.assertEqual(m.npair, 6)
        self.assertIn(4,m.pair_dim)
        anchors = np.array([[.03,0,.03],[0.,0.,.15]])
        pad = measure_pad_contacts(m,d,obj,table,{tip:0},anchors, precision_m=.001,standard_m=.008,
                                   parts=ids,torsional=True)
        self.assertGreater(pad.loads[0],0.)
        native = _contacts(m,d,obj,table,{tip},{tip:0},anchors,.008,parts=ids)
        self.assertAlmostEqual(native['matched'][0],pad.loads[0])
        self.assertAlmostEqual(native['table_n'],pad.table_force)
        self.assertLess(pad.wrench[3],0.)

    def test_coacd_cache_and_witness_normals(self):
        mesh = trimesh.creation.box(extents=(.08,.05,.06))
        opts = dict(seed=0,threshold=.05,max_convex_hull=4)
        a, file = decomposition.decompose(mesh.vertices,mesh.faces,self.folder,opts)
        self.assertGreater(len(a),0)
        with patch('coacd.run_coacd',side_effect=AssertionError):
            _, cached = decomposition.decompose(mesh.vertices,mesh.faces,self.folder,opts)
            self.assertEqual(cached,file)
        normals = decomposition.part_normals(split_box(),np.array([[-.014,0,0],[.014,0,0]]))
        np.testing.assert_allclose(normals,[[1,0,0],[-1,0,0]],atol=1.e-6)

    def test_single_coacd_part_rejects_a_gap_over_the_alignment_limit(self):
        xml = self.folder/'scene.xml'
        parts = split_box()[-1:]
        decomposition.compound_scene(xml, template(xml), parts)
        pose = np.eye(4)
        pose[2,3] = .03
        demo = SimpleNamespace(pose=pose, vertices=parts[0][0])
        placement = DotPlacement(xml, demo, check_surface_gap=True)
        result = placement.check([[.03,0,0],[.034,0,0]], [[1.,0,0],[1.,0,0]])
        self.assertEqual(result['valid'].tolist(), [True, False])

    def test_invalid_barycentrics_retry_only_failed_rows_and_restore_face_ids(self):
        vertices = np.eye(3)
        faces = np.array([[0,0,1], [0,1,2]])
        queries = np.array([[.1,.2,.7],[.25,.5,.25]])
        for signed, function in [(True, 'signed_distance_to_mesh'), (False, 'closest_points_on_mesh')]:
            with self.subTest(signed=signed):
                first = (np.array([.11,.02]), np.array([1,0]),
                         np.array([[.1,.2,.7], [np.nan]*3]))
                retry = (np.array([-.03 if signed else .03]), np.array([0]), queries[1:])
                with patch('point_cloud_utils.'+function, side_effect=[first,retry]) as query:
                    sites, ids, weights, distances = decomposition.closest(
                        queries, vertices, faces, signed=signed)
                self.assertEqual(query.call_count, 2)
                np.testing.assert_array_equal(query.call_args.args[0], queries[1:])
                np.testing.assert_array_equal(query.call_args.args[2], faces[1:])
                np.testing.assert_array_equal(ids, [1,1])
                np.testing.assert_allclose(sites, queries)
                np.testing.assert_allclose(weights, queries)
                np.testing.assert_array_equal(distances, [.11, -.03 if signed else .03])

    def test_projection_does_not_silently_accept_a_broken_mesh(self):
        invalid = (np.array([.01]), np.array([0]), np.full((1,3), np.nan))
        with patch('point_cloud_utils.closest_points_on_mesh', return_value=invalid):
            with self.assertRaisesRegex(ValueError, 'No nondegenerate'):
                decomposition.closest([[0.,0.,0.]], np.eye(3), [[0,0,1]])
            with self.assertRaisesRegex(ValueError, 'unsigned mesh distance'):
                decomposition.closest([[0.,0.,0.]], np.eye(3), [[0,0,1],[0,1,2]])

    def test_thin_face_recovers_edge_and_keeps_signed_distance(self):
        vertices = np.array([[0.,0.,0.], [1.,0.,0.], [2.,1.e-6,0.]])
        faces = np.array([[0,1,2]])
        queries = np.array([[.5,-.1,0.]])
        unstable = np.array([[.49998,.50004,-.00002]])
        for signed in (True,False):
            with self.subTest(signed=signed), patch(
                    'point_cloud_utils.signed_distance_to_mesh',
                    return_value=(np.array([-.09]), np.array([0]), unstable.copy())), patch(
                    'point_cloud_utils.closest_points_on_mesh',
                    return_value=(np.array([.1]), np.array([0]), unstable.copy())):
                sites, ids, weights, dist = decomposition.closest(queries,vertices,faces,signed=signed)
            np.testing.assert_allclose(sites, [[.5,0.,0.]])
            np.testing.assert_allclose(weights, [[.5,.5,0.]])
            np.testing.assert_array_equal(ids,[0])
            np.testing.assert_array_equal(dist,[-.09 if signed else .1])
        interior = decomposition._triangle_witness(np.array([1.,.25e-6,.1]),vertices,.1)
        np.testing.assert_allclose(interior,[.25,.5,.25], atol=1.e-9)

    def test_second_repair_preserves_both_config_backups(self):
        pins = read(Path(suite.__file__).with_name('mesh_retry.json'))
        config = self.folder/'config.json'
        original = self.folder/'config.before-mesh-retry.json'
        second = self.folder/'config.before-thin-triangle-retry.json'
        checkpoint(original,dict(code=pins['before']))
        checkpoint(config,dict(code=pins['zero_area_fix']))
        new = dict(code=pins['after'])
        suite.resume_config(self.folder,new,check_only=True)
        self.assertFalse(second.exists())
        suite.resume_config(self.folder,new,check_only=False)
        self.assertEqual(read(config),new)
        self.assertEqual(read(second)['code'],pins['zero_area_fix'])
        self.assertEqual(read(original)['code'],pins['before'])

    def test_compatible_resume_is_read_only_in_plan_and_backed_up_on_resume(self):
        pins = read(Path(suite.__file__).with_name('mesh_retry.json'))
        old = dict(code={**pins['before'], 'compare/study.py':'unchanged'}, methods=['coacd'])
        new = dict(code={**pins['after'], 'compare/study.py':'unchanged'}, methods=['coacd'])
        config = self.folder/'config.json'
        backup = self.folder/'config.before-mesh-retry.json'
        checkpoint(config,old)
        suite.resume_config(self.folder,new,check_only=True)
        self.assertEqual(read(config), old)
        self.assertFalse(backup.exists())
        for changed in [dict(new, methods=['force']),
                        dict(new,code={**new['code'], 'compare/study.py':'unknown'}),
                        dict(new,code={**new['code'], 'compare/decomposition.py':'unknown'})]:
            with self.assertRaisesRegex(SystemExit, 'same inputs'):
                suite.resume_config(self.folder,changed,check_only=False)
        self.assertFalse(backup.exists())
        suite.resume_config(self.folder,new,check_only=False)
        suite.resume_config(self.folder,new,check_only=False)
        self.assertEqual(read(config), new)
        self.assertEqual(read(backup), old)

    @unittest.skipUnless((MODELS/'leap_hand').exists(), 'Requires LEAP model')
    def test_native_compound_scene_and_leap_actuation(self):
        demo = trimesh.creation.box(extents=(.06,.06,.06))
        hand = suite.get_hand(4,self.folder)
        xml, model = make_scene(demo, hand, self.folder)
        model = decomposition.compound_scene(xml,model,split_box())
        _, _, col, table, hands, _ = native_contact_layout(model,hand)
        scene = DotScene(xml,radius_m=.004,mass_kg=.035,force_limit_n=5.,friction=[.8]*4)
        m = scene.model
        self.assertEqual(object_fingerprint(model,col,table),
                         object_fingerprint(m,m.geom('object_collision').id,m.geom('support_surface').id))
        prepare_motors(model,hand,hands,col,table,leap_cap=.52)
        self.assertEqual(model.npair,2)

    def test_all_methods_from_a_frozen_synthetic_selection_and_resume(self):
        fixture = test_compare_surface.SurfaceTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        demo = fixture.box(.06)
        it = fixture.it
        base = self.folder/'frozen'
        frozen = base/it['case']/'2f'
        frozen.mkdir(parents=True)
        checkpoint(frozen.parent/'source.json',dict(it, files=demo.hashes,pose_kind='original',
                   recording=str(demo.folder),pose=str(demo.pose_path),**demo.variant_info))
        xml = frozen/'scene.xml'
        xml.write_text(fixture.xml.read_text().replace('<worldbody>',
            '<asset><mesh name="object_hull" vertex="0 0 0 .03 0 0 0 .03 0 0 0 .03"/></asset><worldbody>')
            .replace('</mujoco>','<contact><pair geom1="object_collision" geom2="support_surface"/></contact></mujoco>'))
        p = np.array([[-.03,0,0],[.03,0,0]])
        _,idx,bary,_ = decomposition.closest(p,demo.vertices,demo.faces)
        sites = dict(finger_names=['a','b'],human_fingers=[0,1],point_object=p.tolist(),
                     normal_object=(p/.03).tolist(),triangle_id=idx.tolist(),barycentric=bary.tolist(),
                     source_frame_ids_per_finger=[10,10],alignment_m=[0.,0.])
        checkpoint(frozen/'selection.json',dict(method='D_surface',status='placed',support={},sites=sites))
        methods = suite.arms(suite.arguments([]))
        config = dict(fixture.config,baseline=str(base),methods=methods)
        with (patch.object(suite,'get_hand',return_value=binding(2)),
              patch.object(suite.recovery,'rank',return_value=dict(winner=0))):
            for label, spec in methods.items():
                trial, = suite.run_group(self.folder,config,label,it,[2])
                self.assertEqual(trial['stage'],'targets_ready',trial)
                selection = read(self.folder/label/it['case']/'2f/selection.json')
                self.assertEqual(selection['experiment'],spec)
                if spec['kind'] in ('soft','force'):
                    self.assertEqual(selection['sites']['point_object'],sites['point_object'])
                if spec['kind'] == 'force':
                    self.assertAlmostEqual(selection['command_support']['peak_normal_n'],spec['fixed_normal_n'])
                with patch.object(suite,'load_demo',side_effect=AssertionError):
                    self.assertEqual(suite.run_group(self.folder,config,label,it,[2]),[trial])

            # Reuse the frozen IK at one fixed command and reject stale IK metadata.
            checkpoint(frozen/'result.json',dict(stage='dot',fit_max_mm=1.2))
            np.savez(frozen/'fit.npz',controls=[1.])
            label = 'force_2.5N'
            with np.load(self.folder/label/it['case']/'2f/targets.npz') as z:
                saved = dict(z)
            saved.update(selection_sha256=digest(frozen/'selection.json'),
                         trajectory_sha256=digest(frozen/'fit.npz'))
            np.savez(frozen/'targets.npz',**saved)
            with patch('video_grasps.compare.physics.replay_hand'), patch(
                    'video_grasps.compare.physics.fit_targets', side_effect=AssertionError):
                full = dict(config, mode='full')
                trial, = suite.run_group(self.folder/'full',full,label,it,[2])
                self.assertNotIn('error',trial)
                self.assertIn('dot_success',trial)
                out = self.folder/'full'/label/it['case']/'2f'
                self.assertEqual(digest(out/'fit.npz'),digest(frozen/'fit.npz'))
                self.assertEqual(read(out/'search.json')['trials'][0]['command_n'],[2.5,2.5])
                np.savez(frozen/'fit.npz', controls=[2.])
                trial, = suite.run_group(self.folder/'changed',full,label,it,[2])
                self.assertIn('fit or targets changed',trial['error'])

    def test_optimizer_enforces_radius_and_triangle_witnesses(self):
        from test_compare_physics import XML
        from scipy.spatial import ConvexHull
        mesh = trimesh.creation.box(extents=(.06,.06,.06))
        demo = Demo.__new__(Demo)
        demo.vertices, demo.faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
        demo.hull_planes = ConvexHull(demo.vertices).equations
        demo.pose = np.eye(4)
        demo.pose[2,3] = .03
        demo.rotation = demo.pose[:3,:3]
        demo.contact_source = 'haco'
        demo.hashes = {'geometry.npz':'geo','haco_reference.npz':'haco'}
        demo.frame_ids = np.array([5,6])
        xml = self.folder/'scene.xml'
        xml.write_text(XML)
        placement = DotPlacement(xml,demo)
        normals = np.array([[-1.,0.,0.],[1.,0.,0.]])
        p = .03*normals+[0.,.005,0.]
        demo.clouds = [(p[i:i+1],demo.frame_ids[i:i+1]) for i in range(2)]
        demo.variant_weights = [[1.],[1.]]
        _, tri, bary, _ = decomposition.closest(p,demo.vertices,demo.faces)
        raw = dict(method='D_surface', status='placed',sites=dict(
            point_object=p,normal_object=normals,human_fingers=[0,1],finger_names=['a','b'],
            triangle_id=tri,barycentric=bary,source_frame_ids_per_finger=[5,6],alignment_m=[0.,0.]))
        checked = refine_sites.frozen_sites(demo,binding(2),raw,placement)
        out, report = refine_sites.optimize(demo,binding(2),checked,placement,.010,2)
        self.assertLessEqual(max(report['displacement_mm']),10.00001)
        self.assertLess(report['support']['residual'],report['initial_support']['residual'])
        np.testing.assert_allclose(np.einsum('ij,ijk->ik',out['barycentric'],
            demo.vertices[demo.faces[out['triangle_id']]]),out['point_object'])
        np.testing.assert_array_equal(out['source_frame_ids_per_finger'],[5,6])

    def test_control_denominators_and_separate_force_arms(self):
        methods = suite.arms(suite.arguments([]))
        self.assertEqual(len(methods),6)
        with self.assertRaises(ValueError):
            suite.arms(suite.arguments(['--forces','1','1']))
        prior = {}
        for n in (2,3):
            case = item('box')
            row = recovery_batch.baseline_row(self.folder,case,n,recorded(case,n,'input_blocked'),'full')
            prior['box/0',n] = dict(row, method=suite.CONTROL)
        cfg = dict(mode='full',methods=methods,baseline=str(self.folder))
        with patch.object(suite.recovery,'prepare_linkage'):
            suite.evaluate(self.folder,cfg,prior,[],1)
        with (self.folder/'by_hand.csv').open(encoding='utf-8-sig') as f:
            rows = {r['method']:r for r in csv.DictReader(f) if r['fingers']=='all'}
        self.assertEqual(rows['soft']['planned'],'1')
        self.assertEqual(rows['force_2.5N']['planned'],'2')
        self.assertEqual(rows['coacd']['input_blocked'],'2')

    def test_force_diagnostics_keep_higher_force_losses(self):
        methods = suite.arms(suite.arguments(['--experiments','force','--forces','3.75','1','2.5']))
        case = ('demo/0',2)
        old = {case:dict(dot_ok=False,hand_ok=False)}
        new = {label:{case:dict(dot_ok=spec['fixed_normal_n']==2.5, hand_ok=False,
                               dot_attempted=True, hand_evaluated=spec['fixed_normal_n']==2.5)}
               for label,spec in methods.items()}
        result, = suite.force_responses(methods,old,new)
        self.assertTrue(result['lost_at_higher_force'])
        self.assertEqual(result['first_success_n'],2.5)
        self.assertIsNone(result['force_1.0N_hand'])

    def test_constant_command_reaches_probe_controller_and_stays_bounded(self):
        from test_compare_physics import XML
        scene = self.folder/'scene.xml'
        scene.write_text(XML.replace('<worldbody>', '<option cone="elliptic"/><worldbody>'))
        model = mujoco.MjModel.from_xml_path(str(scene))
        demo = Demo.__new__(Demo)
        demo.pose_path = self.folder/'pose.npy'
        demo.folder = self.folder
        demo.pose = np.eye(4)
        demo.pose[2,3] = .03
        demo.vertices = np.array([[-.03,0,-.03],[.03,0,.03]])
        demo.origin, demo.rotation = demo.pose[:3,3], demo.pose[:3,:3]
        np.save(demo.pose_path,demo.pose)
        normals = np.array([[-1.,0,0],[1.,0,0]])
        targets = dict(hand='mock',finger_names=np.array(['a','b']),geometry_sha256='mesh',
                       model_sha256='hand',trajectory_sha256='fit',source_frame_ids_per_finger=np.array([0,1]),
                       normal_object=normals,point_object=.03*normals,triangle_id=[0,1],barycentric=[[1.,0,0]]*2)
        row = {}
        measure_dots(self.folder,model,demo,binding(2),targets,row,fixed_normal_n=2.5,torsion_m=.002)
        saved = read(self.folder/'dot/summary.json')
        self.assertEqual(saved['targets_sha256'],digest(self.folder/'targets.npz'))
        self.assertEqual(saved['controller']['torsion_m'],.002)
        self.assertEqual(saved['controller']['mesh_normal_force_targets_n'],[2.5,2.5])
        self.assertEqual(len(read(self.folder/'search.json')['trials']),1)
        with np.load(self.folder/'dot/episode.npz') as z:
            self.assertLessEqual(np.linalg.norm(z['motor_force_world_n'],axis=2).max(),5.000001)
            self.assertTrue(np.isfinite(z['contact_moment_on_object_world_nm']).all())
