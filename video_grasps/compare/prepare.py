"""Stage local, ignored inputs without modifying the source runs or native catalog."""
import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from ..files import digest

REVISION = 'ac706ae5714a2f82fef5fc0d3216e110d3c2ecc4'
URL = 'https://github.com/Wonikrobotics-git/allegro_hand_ros2_v5-3Finger.git'
ALLEGRO = 'wonik_allegro_v5_3f'
CASES = {
    'apple': 'apple/0/robotiq_2f85/attempt_bx6e39qm',
    'lemon': 'lemon/1/robotiq_2f85/attempt_ktw96ti1',
    'cactus2': 'cactus2/1/leap_hand/attempt_ui6argrx',
}
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/'data'/'compare'
MODELS = ROOT/'models'


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False)+'\n')


def build_allegro(repo, directory):
    rev = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    if rev != REVISION:
        raise ValueError(f'Expected Wonik commit {REVISION}')
    src = repo/'src'/'allegro_hand_controllers'
    urdf = src/'urdf'/'allegro_hand_description_3f.urdf'
    srdf = repo/'src'/'allegro_hand_moveit'/'config'/'allegro_hand.srdf'
    assets = {p.name: p.read_bytes() for p in (src/'meshes').glob('*.stl')}
    original = mujoco.MjModel.from_xml_string(urdf.read_text(), assets=assets)
    if original.nv != 9 or original.nmesh != 5:
        raise ValueError('Expected 3 fingers, 9 hinges, 5 meshes')
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src/'meshes', directory/'assets', dirs_exist_ok=True)
    for f in (repo/'LICENSE', urdf, srdf):
        shutil.copy2(f, directory/f.name)
    xml = directory/'hand.xml'
    mujoco.mj_saveLastXML(str(xml), original)
    tree = ET.parse(xml)
    root = tree.getroot()
    root.set('model', ALLEGRO)
    root.find('compiler').attrib.update(meshdir='assets', fusestatic='false')
    world = root.find('worldbody')
    palm = ET.Element('body', name='palm_link')
    # Reintroduce the fixed palm that the URDF importer welded to the world.
    ET.SubElement(palm, 'inertial', pos='0 0 -0.0475', mass='0.4154', diaginertia='0.0006 0.0006 0.0005')
    for element in list(world):
        world.remove(element)
        palm.append(element)
    world.append(palm)
    contact = ET.SubElement(root, 'contact')
    for pair in ET.parse(srdf).findall('disable_collisions'):
        if pair.get('link2') == 'palm_link' and pair.get('reason') == 'Adjacent':
            ET.SubElement(contact, 'exclude', body1=pair.get('link1'), body2='palm_link')
    if len(contact) != 3:
        raise ValueError('Unexpected adjacent link exclusions')
    # Simulation servo assumptions, not calibrated hardware parameters. Preserve URDF axes and ranges.
    actuator = ET.SubElement(root, 'actuator')
    for i, joint in enumerate(world.iter('joint')):
        joint.attrib.update(damping='.035', frictionloss='.002', armature='.0002')
        ET.SubElement(actuator, 'position', name=f'servo_{i}', joint=joint.get('name'),
                      kp='6', kv='.22', ctrlrange=joint.get('range'), forcerange='-1 1')
    for i, geom in enumerate(world.iter('geom')):
        mesh = geom.get('mesh')
        geom.set('name', f'{mesh}_{i}')
        geom.set('rgba', '.10 .54 .82 1' if mesh == 'f4' else '.18 .21 .26 1')
    ET.indent(tree)
    tree.write(xml, encoding='unicode')
    model = mujoco.MjModel.from_xml_path(str(xml))
    if model.nu != 9 or not np.allclose(model.jnt_range, original.jnt_range):
        raise ValueError('Converted Wonik joint ranges or controls changed')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    if data.ncon:
        raise ValueError('Unexpected initial self contact')
    write_json(directory/'source.json', dict(repository=URL, revision=rev, model_sha256=digest(xml),
               assets={p.name:digest(p) for p in (directory/'assets').glob('*.stl')}))


def stage_data(batch):
    for name, relative in CASES.items():
        attempt = batch/relative
        source = attempt/attempt.parent.name
        folder = DATA/name
        folder.mkdir(parents=True, exist_ok=True)
        files = [source/'geometry.npz', source/'haco_reference.npz', attempt/'05_dot_lift/settled_pose.npy']
        with np.load(files[1]) as haco:
            if str(haco['geometry_sha256']) != digest(files[0]):
                raise ValueError(f'Unpaired HaCO input for {name}')
        for file in files:
            dest = folder/file.name
            if dest.exists() and digest(dest) != digest(file):
                raise FileExistsError(f'Refusing to replace {dest}')
            if not dest.exists():
                shutil.copy2(file, dest)
        write_json(folder/'source.json', dict(source=relative, files={p.name:digest(p) for p in files}))
        print('Prepared', name, folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, default=ROOT.parent/'VideoContacts2RobotGrasps/runs/hrdex_at_contact_hold_rga4772g')
    parser.add_argument('--wonik', type=Path, help='Existing checkout at the pinned revision')
    args = parser.parse_args()
    stage_data(args.batch)
    with tempfile.TemporaryDirectory() as tmp:
        repo = args.wonik or Path(tmp)/'wonik'
        if not args.wonik:
            subprocess.run(['git', 'clone', '--no-checkout', URL, str(repo)], check=True)
            subprocess.run(['git', '-C', str(repo), 'checkout', '--detach', REVISION], check=True)
        build_allegro(repo, MODELS/ALLEGRO)
    print('Prepared', MODELS/ALLEGRO)


if __name__ == '__main__':
    main()
