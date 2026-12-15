"""Independent FK and static-wrench predictors for ordered, fixed DOT proposals."""
import numpy as np

from .fingerprint_attention import contact_tokens, model_factory, predict_cost

PHYSICAL_FEATURES = 16
PRIOR_WEIGHT = .25


def physics_tokens(points, normals, support):
    """Keep COM and gravity in the same frame. No LP results enter these features."""
    weight = np.linalg.norm(support.weight_up)
    arm = (points - support.com) / support.length_m
    global_fields = np.r_[support.weight_up / weight, support.mu, support.min_normal_n / weight,
                          support.limit_n / weight, points.shape[1] / 5.]
    features = np.concatenate((arm, normals, np.cross(arm, -normals),
                               np.broadcast_to(global_fields, (*points.shape[:2], 7))), axis=-1)
    if features.shape != (*points.shape[:2], PHYSICAL_FEATURES) or not np.isfinite(features).all():
        raise ValueError('Invalid wrench features')
    return features.astype(np.float32)


def physics_model(torch):
    """Predict log(1 + normalized LP residual) from a permutation-invariant contact set."""
    nn = torch.nn

    class WrenchAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.encode = nn.Sequential(nn.Linear(PHYSICAL_FEATURES, 48), nn.GELU(), nn.Linear(48, 48))
            self.cross = nn.MultiheadAttention(48, 4, batch_first=True)
            self.norm = nn.LayerNorm(48)
            self.head = nn.Sequential(nn.Linear(96, 64), nn.GELU(), nn.Linear(64, 1), nn.Softplus())

        def forward(self, features):
            x = self.encode(features)
            y, _ = self.cross(x, x, x, need_weights=False)
            h = self.norm(x + y)
            return self.head(torch.cat([h.mean(1), h.amax(1)], dim=1)).squeeze(-1)

    return WrenchAttention()


def score_sets(kinematic, predicted, prior, weight):
    """K and KP share their FK model, video prior, candidate order and tie breaking."""
    k = np.asarray(kinematic) + PRIOR_WEIGHT * np.asarray(prior)
    p = np.asarray(predicted)
    if (k.ndim != 1 or not len(k) or p.shape != k.shape or not np.isfinite(k).all()
            or not np.isfinite(p).all() or (p < 0).any() or not np.isfinite(weight) or weight < 0):
        raise ValueError('Invalid prediction or fusion weight')
    return {'K': k, 'KP': k + weight*p}


def geometry_cost(queries, atlas):
    a = queries[..., :6].reshape(len(queries), -1)
    b = atlas[..., :6].reshape(len(atlas), -1)
    square = (a*a).sum(1)[:, None] + (b*b).sum(1) - 2*(a @ b.T)
    return np.sqrt(np.maximum(square, 0.) / queries.shape[1])


def train_kinematics(torch, fingerprints, epochs, seed):
    """Shared original FingerprintAttention. Supervision comes exclusively from native FK."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = model_factory(torch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    training = {}
    for n, data in fingerprints.items():
        atlas, queries = data['atlas_tokens'], data['train_tokens']
        costs = geometry_cost(queries, atlas)
        training[n] = (torch.from_numpy(queries), torch.from_numpy(atlas), torch.from_numpy(costs),
                       np.argsort(costs, axis=1, kind='stable'))
    for _ in range(epochs):
        for n in rng.permutation(sorted(training)):
            queries, atlas, labels, order = training[n]
            # Sample nearest, intermediate and broad matches, equally for each hand.
            k = min(8, len(atlas)//2)
            near = rng.integers(k, min(64, len(atlas)), size=(len(queries), k))
            matches = np.column_stack([order[:, :k], np.take_along_axis(order, near, axis=1),
                                       rng.integers(len(atlas), size=near.shape)]).ravel()
            rows = np.repeat(np.arange(len(queries)), 3*k)
            for ids in np.array_split(rng.permutation(len(rows)), (len(rows)+255)//256):
                a, b = rows[ids], matches[ids]
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.smooth_l1_loss(model(queries[a], atlas[b]), labels[a, b], beta=.15)
                loss.backward()
                optimizer.step()
    model.eval()
    measurements = {}
    for n, data in fingerprints.items():
        held, atlas = data['validation_tokens'], data['atlas_tokens']
        true = geometry_cost(held, atlas)
        best = predict_cost(torch, model, held, atlas).argmin(axis=1)
        measurements[str(n)] = dict(retrieved=float(true[np.arange(len(held)), best].mean()),
                                     best_possible=float(true.min(axis=1).mean()),
                                     top5=float((true.argsort(axis=1)[:, :5] == best[:, None]).any(1).mean()))
    return model, measurements


def fit_wrench(torch, training, epochs, seed):
    """Group mini-batches by digit count to avoid padded or masked fake contacts."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = physics_model(torch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    batches = {}
    for n in sorted({r['physical'].shape[1] for r in training}):
        records = [r for r in training if r['physical'].shape[1] == n]
        x = np.concatenate([r['physical'] for r in records])
        y = np.log1p(np.concatenate([r['residual'] for r in records])).astype(np.float32)
        batches[n] = torch.from_numpy(x), torch.from_numpy(y)
    if not batches:
        raise ValueError('Empty training fold')
    for _ in range(epochs):
        tasks = [(n, ids) for n, (x, _) in batches.items()
                 for ids in np.array_split(rng.permutation(len(x)), (len(x)+255)//256)]
        rng.shuffle(tasks)
        for n, ix in tasks:
            x, y = batches[n]
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(x[ix]), y[ix])
            loss.backward()
            optimizer.step()
    return model.eval()


def predict_kinematics(torch, records, fingerprints, model):
    for n, data in fingerprints.items():
        same = [r for r in records if r['points'].shape[1] == n]
        # Bound candidate x atlas memory on the full corpus.
        for start in range(0, len(same), 32):
            group = same[start:start+32]
            tokens = contact_tokens(np.concatenate([r['points'] for r in group]),
                                    np.concatenate([r['normals'] for r in group]))
            costs = predict_cost(torch, model, tokens, data['atlas_tokens'])
            offset = 0
            for r in group:
                part = costs[offset:offset+len(r['points'])]
                r['kinematic'] = part.min(1)
                r['atlas_index'] = part.argmin(1)
                offset += len(part)
