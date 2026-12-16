"""Use the promoted learned pose matcher without PyTorch (plain numpy), for the pipeline's Python 3.9 environment.

The promoted model is named in work/matcher/current.json (written only by matcher_auto.py after it passed every
gate). No file there = no promoted model = every caller keeps the current DTW matcher.

  active()            -> Matcher or None
  Matcher.embed(F)    F = (features, mirrored features) of one clip (match_v2.load / split_long.feats output)
                      -> (e, e_mirror), unit vectors
  Matcher.refs(X, Xm, meta)   embeddings of reference clips (cached ones from the model's own run, else computed)

The numpy forward pass is checked against PyTorch on real clips when the model is trained (matcher_train.py final:
max difference must stay below 1e-3, or the model is not saved), and matcher_auto.py re-checks the saved
embeddings before promoting.
"""
import json, math, os
import numpy as np
from scipy.special import erf as _erf

H = os.path.expanduser('~/tsl-one-s-v2')
CURRENT = f'{H}/work/matcher/current.json'


def _gelu(x):
    return 0.5 * x * (1 + _erf(x / math.sqrt(2)))


def _conv(x, W, b, d=1, pad=0):
    """x (C_in, T), W (C_out, C_in, K) -> (C_out, T) (stride 1, 'same' length with the given padding)"""
    K = W.shape[2]; T = x.shape[1]
    xp = np.pad(x, ((0, 0), (pad, pad)))
    out = np.zeros((W.shape[0], T), np.float32)
    for k in range(K):
        out += W[:, :, k] @ xp[:, k * d:k * d + T]
    return out + b[:, None]


def _bn(x, p, eps=1e-5):
    return (x - p['running_mean'][:, None]) / np.sqrt(p['running_var'][:, None] + eps) * p['weight'][:, None] + p['bias'][:, None]


class Matcher:
    def __init__(self, run_dir):
        self.run = run_dir
        w = np.load(f'{run_dir}/weights.npz')
        self.w = {k: w[k].astype(np.float32) for k in w.files}
        self.meta = json.load(open(f'{run_dir}/meta.json'))
        z = np.load(f'{run_dir}/embeddings.npz')
        self.cache = {str(c): i for i, c in enumerate(z['clips'])}
        self.E, self.Em = z['E'].astype(np.float32), z['Em'].astype(np.float32)
        self.name = os.path.basename(run_dir)

    def _p(self, prefix):
        return {k[len(prefix):]: v for k, v in self.w.items() if k.startswith(prefix)}

    def _one(self, x):                                              # x (40, 88)
        w = self.w
        h = _gelu(_bn(_conv(x.T.astype(np.float32), w['inp.0.weight'], w['inp.0.bias'], 1, 2), self._p('inp.1.')))
        for i, d in enumerate((1, 2, 4, 8)):
            g = _conv(h, w[f'blocks.{i}.0.weight'], w[f'blocks.{i}.0.bias'], d, d)
            h = h + _gelu(_bn(g, self._p(f'blocks.{i}.1.')))
        a = _conv(h, w['att.weight'], w['att.bias'])[0]
        a = np.exp(a - a.max()); a /= a.sum()
        z = np.concatenate([(h * a).sum(1), h.max(1)])
        e = w['out.weight'] @ z + w['out.bias']
        return e / (np.linalg.norm(e) + 1e-12)

    def embed(self, F):
        return self._one(F[0]), self._one(F[1])

    def refs(self, X, Xm, meta):
        out = np.zeros((len(meta), self.E.shape[1]), np.float32)
        for i, m in enumerate(meta):
            j = self.cache.get(m[0])
            out[i] = self.E[j] if j is not None else self._one(X[i])
        return out


_active = {}


def active():
    """the promoted model, or None (then callers use DTW). Cached per process."""
    if 'm' not in _active:
        m = None
        cand = os.environ.get('TSL_MATCHER_CANDIDATE', '')     # set only by matcher_auto.py for its own test runs, so a
        if cand:                                               # candidate is never seen by any other job
            m = Matcher(f'{H}/work/matcher/runs/{cand}')
        elif os.path.exists(CURRENT) and os.environ.get('TSL_MATCHER', '') != 'dtw':   # TSL_MATCHER=dtw: force the old one
            cur = json.load(open(CURRENT))
            m = Matcher(f'{H}/work/matcher/runs/{cur["run"]}')
        _active['m'] = m
    return _active['m']
