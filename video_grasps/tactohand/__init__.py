"""Separate TactoHand prediction cache and paired HRDexDB evaluations."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT/'.cache/tactohand/upstream'
ENV = Path(os.environ.get('TH_ENV', '~/.local/share/iros2027/tactohand-venv')).expanduser().resolve()
WEIGHTS = ROOT/'checkpoints/tactohand'
RUNS = ROOT/'runs/tactohand_v1'
REV = 'ab4b950590f52ada876d60ef2cedbb45c2f7d28d'
MODEL_REV = '64fd5067d44959d990ad260d4a164e9366ee0bfd'
HASHES = {
    'tactohand.yaml': '3e9e9c1e4d96cdb4571ee883362055454d0be6ff794a0fea80518a08f043c428',
    'tactohand.ckpt': 'a5df34bc48978fb77f1c45a1c0d3f5dfe3cae1f0542b2a4074cc5495880f11eb',
}
