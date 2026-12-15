"""Install the official inference code and verified model in isolated paths."""
import fcntl
import subprocess

from . import ENV, HASHES, MODEL_REV, REV, ROOT, UPSTREAM, WEIGHTS
from ..files import digest


def check_source():
    def git(*args):
        return subprocess.check_output(['git', '-C', str(UPSTREAM), *args], text=True).strip()
    if git('rev-parse', 'HEAD') != REV or git('status', '--porcelain', '--untracked-files=normal'):
        raise ValueError(f'Expected a clean TactoHand checkout at {REV} in {UPSTREAM}')


def fetch(name, expected):
    dst = WEIGHTS/name
    if dst.exists():
        if digest(dst) != expected:
            raise ValueError(f'Unexpected file at {dst}. Preserve it under another name before retrying.')
        return
    url = f'https://huggingface.co/zhenqis123/TactoHand/resolve/{MODEL_REV}/{name}'
    part = dst.with_suffix(dst.suffix+'.part')
    if not part.exists() or digest(part) != expected:
        subprocess.run(['curl', '-fL', '--progress-bar', '--retry', '5', '-C', '-', '-o', str(part), url],
                       check=True)
    if digest(part) != expected:
        raise ValueError(f'Checksum failed for {part}. Move the incomplete file aside and rerun setup.')
    part.replace(dst)


def install():
    if ENV == (ROOT/'.venv').resolve() or ((ENV/'bin/python').exists() and not (ENV/'pyvenv.cfg').is_file()):
        raise ValueError('TH_ENV must be separate from the simulation environment')
    if not UPSTREAM.exists():
        UPSTREAM.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', '-c', 'core.filemode=false', 'clone', '--no-checkout',
                        'https://github.com/BeingBeyond/Tactohand.git', str(UPSTREAM)], check=True)
        subprocess.run(['git', '-C', str(UPSTREAM), 'checkout', '--detach', REV], check=True)
    check_source()
    py = ENV/'bin/python'
    if not py.exists():
        subprocess.run(['uv', 'venv', '--python', '3.11', str(ENV)], check=True)
    subprocess.run([str(py), '-c', 'import sys; assert sys.version_info[:2] == (3,11)'], check=True)
    # Import via the pinned source tree. No training/visualization packages or MANO assets needed.
    subprocess.run(['uv', 'pip', 'install', '--python', str(py), '--torch-backend=cu128',
                    'torch==2.10.0', 'torchvision==0.25.0', 'timm==1.0.25', 'numpy==1.26.4',
                    'opencv-python-headless==4.11.0.86', 'omegaconf==2.3.0', 'safetensors>=0.4'],
                   check=True)
    for name, expected in HASHES.items():
        fetch(name, expected)
    subprocess.run([str(py), '-B', '-m', 'video_grasps.tactohand.predict', '--check'], check=True, cwd=ROOT)


if __name__ == '__main__':
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    with (WEIGHTS/'.setup.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        install()
