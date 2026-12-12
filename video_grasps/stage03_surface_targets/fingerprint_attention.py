"""Rank ordered contact sets with the shared dot–fingerprint model."""
import numpy as np


POSITION_SCALE_M = .02
NORMAL_WEIGHT = .40
SCHEMA = "multihand_fingerprint_attention_v1"
FEATURES = 11


def contact_tokens(points, outward):
    """Contact frame with assigned roles and a defined two-jaw axis."""
    points, outward = np.asarray(points, dtype=float), np.asarray(outward, dtype=float)
    if (points.ndim != 3 or points.shape[2] != 3 or not 2 <= points.shape[1] <= 5
            or points.shape != outward.shape or not np.isfinite(points).all()
            or not np.allclose(np.linalg.norm(outward, axis=-1), 1., atol=1e-5)):
        raise ValueError("Expected two to five ordered mesh points and corresponding unit normals")
    x = points[:, 1] - points[:, 0]
    separation = np.linalg.norm(x, axis=1)
    if np.any(separation < 1e-6):
        raise ValueError("A candidate has identical first two contact sites")
    x /= separation[:, None]
    offsets = points - points.mean(axis=1, keepdims=True)
    normal_side = outward - np.sum(outward * x[:, None], axis=2, keepdims=True) * x[:, None]
    point_side = offsets - np.sum(offsets * x[:, None], axis=2, keepdims=True) * x[:, None]
    rows = np.arange(len(points))
    y = point_side[rows, np.linalg.norm(point_side, axis=2).argmax(axis=1)]
    collinear = np.linalg.norm(y, axis=1) < 1e-7
    y[collinear] = normal_side[rows, np.linalg.norm(normal_side, axis=2).argmax(axis=1)][collinear]
    axial = np.linalg.norm(y, axis=1) < 1e-7
    if axial.any():
        # Parallel jaws with axial normals encode no transverse information.
        axes = np.eye(3)[np.abs(x[axial]).argmin(axis=1)]
        y[axial] = axes - (axes * x[axial]).sum(axis=1, keepdims=True) * x[axial]
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    basis = np.stack((x, y, np.cross(x, y)), axis=-1)
    pos = (offsets @ basis) / POSITION_SCALE_M
    normals = (outward @ basis) * NORMAL_WEIGHT
    roles = np.broadcast_to(np.eye(5)[:points.shape[1]], (*points.shape[:2], 5))
    return np.concatenate((pos, normals, roles), axis=-1).astype(np.float32)


def load_data(path):
    with np.load(path, allow_pickle=False) as source:
        if str(source["schema"]) != SCHEMA:
            raise ValueError("Incompatible multihand attention dataset")
        result = dict(source)
    count = int(result["finger_count"])
    if not 2 <= count <= 5:
        raise ValueError("Unexpected number of fingers in the native atlas")
    for key in ("atlas_tokens", "train_tokens", "validation_tokens"):
        x = result[key]
        if x.ndim != 3 or x.shape[1:] != (count, FEATURES) or not len(x) or not np.isfinite(x).all():
            raise ValueError(f"Invalid {key} for the {count}-finger hand")
    return result


def model_factory(torch, input_features=FEATURES):
    nn = torch.nn

    class FingerprintAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.target_encoder = nn.Sequential(nn.Linear(input_features, 32), nn.GELU(), nn.Linear(32, 32))
            self.pad_encoder = nn.Sequential(nn.Linear(input_features, 32), nn.GELU(), nn.Linear(32, 32))
            self.cross = nn.MultiheadAttention(32, 4, batch_first=True)
            self.norm = nn.LayerNorm(32)
            self.head = nn.Sequential(nn.Linear(32 * 3 + 6, 64), nn.GELU(), nn.Linear(64, 1), nn.Softplus())

        def forward(self, targets, fingerprints):
            goal = self.target_encoder(targets)
            pads = self.pad_encoder(fingerprints)
            matched, _ = self.cross(goal, pads, pads, need_weights=False)
            match = self.norm(goal + matched)
            # The residual retains the assigned digit correspondence through cross-attention.
            residual = torch.abs(targets[..., :6] - fingerprints[..., :6])
            token_cost = self.head(torch.cat((goal, pads, match, residual), dim=-1))
            return token_cost.mean(dim=1).squeeze(-1)

    return FingerprintAttention()


def predict_cost(torch, model, queries, atlas, batch=2048):
    answer = np.empty((len(queries), len(atlas)), dtype=np.float32)
    flat = answer.ravel()
    with torch.inference_mode():
        for start in range(0, len(flat), batch):
            end = min(start + batch, len(flat))
            query_ids, atlas_ids = np.divmod(np.arange(start, end), len(atlas))
            values = model(torch.from_numpy(queries[query_ids]), torch.from_numpy(atlas[atlas_ids]))
            flat[start:end] = values.numpy()
    if not np.isfinite(answer).all():
        raise ValueError("Non-finite attention scores")
    return answer


def rank_contact_sets(dataset, checkpoint, points, normals, temporal_cost):
    import torch

    data = load_data(dataset)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    torch.set_num_threads(1)
    count = int(data["finger_count"])
    if weights["schema"] != SCHEMA or weights["models"].get(count) != str(data["model_sha256"]):
        raise ValueError("Attention weights were trained on a different native model")
    targets = contact_tokens(points, normals)
    if targets.ndim != 3 or targets.shape[1:] != (count, FEATURES) or not np.isfinite(targets).all():
        raise ValueError("Mesh queries do not agree with the atlas finger count")
    model = model_factory(torch, input_features=FEATURES)
    model.load_state_dict(weights["weights"])
    model.eval()
    scores = predict_cost(torch, model, targets, data["atlas_tokens"])
    cost = np.asarray(temporal_cost)
    if cost.shape != (len(targets),) or not np.isfinite(cost).all():
        raise ValueError("Expected one temporal cost per ordered contact set")
    return scores, np.argsort(scores.min(axis=1) + .25 * cost, kind="stable")
