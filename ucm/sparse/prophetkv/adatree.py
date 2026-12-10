"""Fixed chunk-specific AdaTree routing from the native post-S4 probe."""
import math
from numbers import Integral

from runner.tree.prophetkv import METHOD


FEATURE_NAMES = ('spatial64_L17', 'spatial64_L43')
FEATURE_NAMES_2048 = ('D60_p90', 'T5_1_mean', 'D20_mean')
PROTOCOL = 'adatree-v1.3-spatial64-treekv-qc'
PROTOCOL_2048 = 'adatree-v1.3-chunk2048-treekv-qc'


def feature_names(chunk_size=4096):
    if type(chunk_size) is not int or chunk_size not in (2048, 4096):
        raise ValueError('AdaTree requires an explicit chunk size of 2048 or 4096')
    return FEATURE_NAMES if chunk_size == 4096 else FEATURE_NAMES_2048


def protocol_for(chunk_size=4096):
    feature_names(chunk_size)
    return PROTOCOL if chunk_size == 4096 else PROTOCOL_2048


def route_features(*values, chunk_size=4096, **features):
    """CPU receipt validation, with the same inclusive thresholds as the GPU."""
    names = feature_names(chunk_size)
    if values:
        if features or len(values) != len(names):
            raise ValueError('Invalid AdaTree feature vector')
        features = dict(zip(names, values))
    if set(features) != set(names):
        raise ValueError('Invalid AdaTree feature names')
    values = tuple(features[name] for name in names)
    if any(not math.isfinite(v) or not 0 <= v <= 1 + 1e-12 for v in values):
        raise ValueError('Invalid AdaTree features')
    if chunk_size == 2048:
        d60, retention, d20 = values
        percent = (5 if retention <= .737 else 20) if d60 <= .734 else (20 if d20 <= .693 else 60)
    else:
        early, late = values
        percent = 5 if max(early, late) <= .38 else 20 if (3 * early + late) / 4 <= .40 else 60
    return f'{METHOD}-{percent}'


def compute_features(raw, scores, boundaries, chunk_size=4096, *, tp_group=None):
    """Reduce native layer-by-eligible-token attention to the routing features.

    With a TP group, raw contains the local head means; otherwise it contains
    the global head means. The native FP32 token ranking is unchanged.
    """
    import torch

    feature_names(chunk_size)
    b = tuple(boundaries)
    if (len(b) < 4 or any(not isinstance(x, Integral) or isinstance(x, bool) for x in b)
            or b[0] != 0 or any(z <= a for a, z in zip(b, b[1:]))):
        raise ValueError('Invalid AdaTreeV1 boundaries')
    n = b[-2] - b[1]
    if (not isinstance(raw, torch.Tensor) or not isinstance(scores, torch.Tensor)
            or raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[1] != n
            or scores.shape != (n,) or raw.device != scores.device
            or not raw.is_floating_point() or not scores.is_floating_point()):
        raise ValueError('Expected native layer-by-eligible-token attention and scores')
    if chunk_size == 4096:
        if raw.shape[0] <= 42:
            raise ValueError('The chunk4096 router requires decoder layers 17 and 43')
        raw = raw[[16, 42]]
    a = raw.double()
    if tp_group is not None:
        from vllm.distributed import tensor_model_parallel_all_reduce
        a = tensor_model_parallel_all_reduce(a) / tp_group.world_size
    if chunk_size == 4096:
        # Native captures stored the globally averaged attention in FP32.
        a = a.float().double()
    total = a.sum(-1, keepdim=True)
    valid = (torch.isfinite(a).all() & (a >= 0).all()
             & torch.isfinite(scores).all() & torch.isfinite(total).all() & (total > 0).all())
    if not bool(valid):
        raise ValueError('Invalid native eligible attention or scores')
    if chunk_size == 4096:
        masses = torch.nn.functional.pad(a, (0, -n % 64)).reshape(2, -1, 64).sum(-1)
        widths = torch.full_like(masses[0], 64)
        widths[-1] = (n - 1) % 64 + 1
        return total.flatten().square() / (n * (masses.square() / widths).sum(-1))

    order = torch.argsort(scores, descending=True, stable=True)
    ends = torch.tensor([x - b[1] - 1 for x in b[2:-1]], device=raw.device)
    return _features_2048(a / total, order, ends)


def _features_2048(p, order, ends):
    """Exact native residual geometry and layerwise 5% / 1% tail retention."""
    import torch

    n = p.shape[-1]
    # This is the offline retention definition: one minus ranked cumulative
    # coverage, then a ratio per layer before taking the layer mean.
    ranked = p.index_select(-1, order).cumsum(-1)
    residual = {}
    for rate in (.01, .05):
        count = math.floor(rate * n)
        residual[rate] = 1 - ranked[:, count - 1] if count else torch.ones_like(p[:, 0])
    retention = (residual[.05] / residual[.01].clamp_min(1e-15)).mean()
    spread = {}
    tail = torch.ones(n, dtype=torch.bool, device=p.device)
    for rate in (.20, .60):
        tail[order[:math.floor(rate * n)]] = False
        cumulative = (p * tail).cumsum(-1).index_select(-1, ends)
        q = torch.cat((cumulative[:, :1], cumulative[:, 1:] - cumulative[:, :-1]), dim=-1)
        squared = q.square().sum(-1)
        if not bool((squared > 0).all()):
            raise ValueError('Zero residual attention: chunk spread is undefined')
        spread[rate] = q.sum(-1).square() / (q.shape[-1] * squared)
    return torch.stack((torch.quantile(spread[.60], .90, interpolation='linear'),
                        retention, spread[.20].mean()))


def decide(features, chunk_size=4096):
    """Return the chunk-specific repair percentage without feature rounding."""
    import torch

    names = feature_names(chunk_size)
    if (not isinstance(features, torch.Tensor) or features.shape != (len(names),)
            or not features.is_floating_point()):
        raise ValueError('Expected AdaTree feature vector ' + str(names))
    if not bool(torch.isfinite(features).all() & (features >= 0).all()
                & (features <= 1 + 1e-12).all()):
        raise ValueError('Invalid AdaTree features')
    if chunk_size == 2048:
        d60, retention, d20 = features.double().unbind()
        return torch.where(d60 <= .734, torch.where(retention <= .737, 5, 20),
                           torch.where(d20 <= .693, 20, 60))
    early, late = features.double().unbind()
    return torch.where(torch.maximum(early, late) <= .38, 5,
                       torch.where((3 * early + late) / 4 <= .40, 20, 60))
