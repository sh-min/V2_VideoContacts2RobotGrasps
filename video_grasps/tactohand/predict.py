"""Run the official temporal model once per recording, independent of the robot hands."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from . import HASHES, MODEL_REV, REV, RUNS, UPSTREAM, WEIGHTS
from .setup import check_source
from ..files import digest

CACHE = RUNS/'contacts'
SIGNATURE = dict(estimator='TactoHand', model_rev=MODEL_REV, source_rev=REV, checkpoint=HASHES['tactohand.ckpt'],
                 predictor=digest(Path(__file__)), protocol='three_offsets_10hz_full_rgb_v1')


def recording(baseline, item):
    """Read only alignment and video metadata from the original contact archive."""
    src = json.loads((baseline/item['case']/'source.json').read_text())
    folder = Path(src['recording'])
    old = folder/'haco_reference.npz'
    if digest(old) != src['files'][old.name]:
        raise ValueError(f'Changed video provenance at {old}')
    with np.load(old, allow_pickle=False) as h, np.load(folder/'geometry.npz', allow_pickle=False) as g:
        ids = g['source_frame_ids']
        if (str(h['side']) != 'right' or str(h['vertex_topology']) != 'MANO-right-778'
                or not np.array_equal(h['source_frame_ids'], ids) or float(g['fps']) != 30.
                or len(ids) < 3 or not np.array_equal(ids, np.arange(len(ids)))):
            raise ValueError(f"Expected contiguous 30 Hz right MANO data for {item['case']}")
        video = Path(str(h['source_video']))
        if not video.is_file():
            raise FileNotFoundError(video)
        return dict(case=item['case'], video=str(video), source_video_sha256=str(h['source_video_sha256']),
                    geometry_sha256=src['files']['geometry.npz'], camera_id=str(h['camera_id']),
                    frames=len(ids), vertex_topology='MANO-right-778', **SIGNATURE)


def path_for(case):
    return CACHE/case/'tactohand.npz'


def valid(prob, frames):
    if (prob.shape != (frames, 778) or prob.dtype != np.float32 or not np.isfinite(prob).all()
            or prob.min() < 0 or prob.max() > 1):
        raise ValueError('Expected one finite right-hand contact probability per frame and MANO vertex')
    return prob


def read_probs(path, meta):
    with np.load(path, allow_pickle=False) as data:
        if (json.loads(str(data['metadata'])) != meta or
                not np.array_equal(data['source_frame_ids'], np.arange(meta['frames']))):
            raise ValueError(f'Incompatible TactoHand recording or frame IDs at {path}')
        return valid(data['probabilities'], meta['frames'])


def save_probs(path, meta, prob):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, metadata=json.dumps(meta, sort_keys=True),
                        source_frame_ids=np.arange(meta['frames']), probabilities=valid(prob, meta['frames']))
    tmp.replace(path)


def windows(count, length=32):
    """Match upstream full-video inference: half-overlap, deepest interior, first on ties."""
    length = min(length, count)
    if length <= 0:
        raise ValueError('Empty clip')
    starts = list(range(0, count-length+1, max(1, length//2)))
    if starts[-1] != count-length:
        starts.append(count-length)
    coverage = np.full(count, -1)
    margin = np.minimum(np.arange(length), np.arange(length)[::-1])
    for start in starts:
        idx = np.arange(start, start+length)
        replace = margin > coverage[idx]
        coverage[idx[replace]] = margin[replace]
        yield idx, replace


def interleave(count, decode):
    # Use the same 100 ms frame spacing for all three streams. No interpolation,
    # frame repetition, or substitution from geometry or a different estimator.
    out = np.full((count, 778), np.nan, dtype=np.float32)
    for phase in range(3):
        stream = np.arange(phase, count, 3)
        for idx, replace in windows(len(stream)):
            ids = stream[idx]
            scores = valid(decode(ids), len(ids))
            out[ids[replace]] = scores[replace]
    return valid(out, count)


def right_contact(output):
    """Same gating as upstream decode_predictions. Hands are [left, right]."""
    gate = output['contact_gate_10hz'][0, :, 1].float().sigmoid()
    conditional = output['contact_logits_10hz'][0, :, 1].float().sigmoid()
    return (gate[:, None]*conditional).cpu().numpy()


def infer(meta, network, device):
    import cv2
    import torch
    from training.infer_tactohand import indexed_video_frames

    path = Path(meta['video'])
    count = meta['frames']
    if digest(path) != meta['source_video_sha256']:
        raise ValueError(f'Video changed after original evaluation: {path}')
    capture = cv2.VideoCapture(str(path))
    try:
        if (not capture.isOpened() or abs(capture.get(cv2.CAP_PROP_FPS)-30.) > .01
                or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != count):
            raise ValueError(f'Video FPS or frame count mismatch: {path}')
    finally:
        capture.release()
    # The official backbone runs independently per frame. Cache features across
    # overlapping temporal windows, in small batches for the 16 GB GPU.
    clips = indexed_video_frames(path, np.arange(count), 256)
    with torch.inference_mode():
        features = []
        try:
            for start in range(0, count, 16):
                rgb = np.stack([next(clips) for _ in range(min(16, count-start))])
                features.append(network._backbone_forward(torch.from_numpy(rgb).to(device)))
        finally:
            clips.close()
        feats = torch.cat(features)

        def decode(ids):
            output = network.forward_features(feats[torch.as_tensor(ids, device=device)][None], compute_force=False)
            return right_contact(output)

        return interleave(count, decode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--manifest', type=Path)
    args = parser.parse_args()
    check_source()
    sys.path.insert(0, str(UPSTREAM))
    import torch
    import cv2
    from training.tactohand_wrench.runtime.checkpoints import load_network, load_prediction_config
    from training.tactohand_wrench.runtime.inference import validate_inference_config
    from training.tactohand_wrench.nn.network import QueryForceWrenchNetwork

    if not torch.cuda.is_available():
        raise RuntimeError('TactoHand needs the isolated CUDA environment and a visible GPU')
    cv2.setNumThreads(1)
    print(f'TactoHand: torch {torch.__version__}, {torch.cuda.get_device_name(0)}', flush=True)
    for name, expected in HASHES.items():
        if digest(WEIGHTS/name) != expected:
            raise ValueError(f'Unexpected weights or configuration at {WEIGHTS/name}')
    cfg = load_prediction_config(WEIGHTS/'tactohand.yaml')
    validate_inference_config(cfg)
    if not all(hasattr(QueryForceWrenchNetwork, k) for k in ('_backbone_forward', 'forward_features')):
        raise RuntimeError('Incompatible inference API')
    if (cfg.data.target_fps, cfg.data.sequence_length, cfg.data.image_size) != (10,32,256):
        raise ValueError('Unexpected prediction clock or image size')
    if args.check:
        return
    entries = json.loads(args.manifest.read_text())
    network = load_network(cfg, WEIGHTS/'tactohand.ckpt', 'cuda')
    for i, meta in enumerate(entries, 1):
        dest = path_for(meta['case'])
        if dest.exists():
            read_probs(dest, meta)
        else:
            save_probs(dest, meta, infer(meta, network, 'cuda'))
        print(f"[{i}/{len(entries)}] TactoHand {meta['case']} ({meta['frames']} frames)", flush=True)


if __name__ == '__main__':
    main()
