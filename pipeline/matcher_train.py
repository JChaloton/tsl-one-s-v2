"""Train the learned pose matcher and measure it on signers it has not seen.

usage: matcher_train.py cv [--folds 0,1,2,3,4] [--epochs 60] [--shuffle-labels] [--tag NAME]
       matcher_train.py final [--epochs 60]        train on everyone -> the model the pipeline would use
       (run with ~/miniconda3/envs/spoter_python310/bin/python; needs work/matcher/feats.npz from matcher_features.py)

Model: a small temporal convolution network turns a clip's 40 x 88 features (the current matcher's own features:
both hands' position and finger shape) into a 256-number fingerprint. Trained so that clips of the same gloss get
close fingerprints whatever the signer (cosine classifier with a margin over all glosses). Matching then works like
the current matcher, with the DTW distance replaced by the fingerprint distance (min over the mirrored clip, for
left-handed signers), so it can be compared one to one (matcher_eval.py).

Training labels: matcher_common.TRAIN_OK (keep / v1_link / auto / reviewed); never 'spoken'.
cv: for each fold, the fold's signers are left out of training entirely; then the fold's GOLD clips are ranked
against other signers' clips (matcher_eval.rank_all). --shuffle-labels is the alarm test: a model trained on
shuffled labels must come out far worse than the current matcher, or the measurement cannot be trusted.
Safety: lowest CPU priority; killed first if memory runs out; refuses to start, or stops after saving, when free
memory is below matcher_common.MIN_FREE_MB.
Output: work/matcher/runs/<time>_<tag>/ (cv.json with every fold's numbers, the settings, the training data hash).
"""
import argparse, hashlib, json, os, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matcher_common as mc
import matcher_eval as me

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


class Net(nn.Module):
    def __init__(self, d_in=88, w=192, emb=256):
        super().__init__()
        self.inp = nn.Sequential(nn.Conv1d(d_in, w, 5, padding=2), nn.BatchNorm1d(w), nn.GELU())
        self.blocks = nn.ModuleList([nn.Sequential(nn.Conv1d(w, w, 3, padding=d, dilation=d), nn.BatchNorm1d(w), nn.GELU(),
                                                   nn.Dropout(0.1)) for d in (1, 2, 4, 8)])
        self.att = nn.Conv1d(w, 1, 1)
        self.out = nn.Linear(2 * w, emb)

    def forward(self, x):                                       # x: (B, 40, 88)
        h = self.inp(x.transpose(1, 2))
        for b in self.blocks:
            h = h + b(h)
        a = torch.softmax(self.att(h), -1)
        z = torch.cat([(h * a).sum(-1), h.amax(-1)], 1)
        return Fn.normalize(self.out(z), dim=1)


class CosHead(nn.Module):
    def __init__(self, emb, n, s=30.0, m=0.25):
        super().__init__(); self.W = nn.Parameter(torch.randn(n, emb) * 0.01); self.s, self.m = s, m

    def forward(self, z, y):
        c = z @ Fn.normalize(self.W, dim=1).t()
        return self.s * (c - self.m * Fn.one_hot(y, c.shape[1]))


def augment(x, xm):
    B, T, D = x.shape
    use_m = torch.rand(B, device=x.device) < 0.2                # some signers are left-handed
    x = torch.where(use_m[:, None, None], xm, x)
    lo = torch.rand(B, device=x.device) * 0.15; hi = 1 - torch.rand(B, device=x.device) * 0.15
    t = lo[:, None] + (hi - lo)[:, None] * torch.linspace(0, 1, T, device=x.device)[None]
    pos = t * (T - 1); i0 = pos.floor().long().clamp(0, T - 1); i1 = (i0 + 1).clamp(max=T - 1); w = (pos - i0)[..., None]
    g = lambda i: torch.gather(x, 1, i[..., None].expand(-1, -1, D))
    x = g(i0) * (1 - w) + g(i1) * w
    return x * (1 + 0.05 * torch.randn(B, 1, 1, device=x.device)) + 0.01 * torch.randn_like(x)


def load():
    z = np.load(mc.FEATS)
    clips = [str(c) for c in z['clips']]
    return clips, {c: i for i, c in enumerate(clips)}, z['X'].astype(np.float32), z['Xm'].astype(np.float32)


def train(X, Xm, y, epochs, log, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    n_cls = int(y.max()) + 1
    net, head = Net().to(DEV), CosHead(256, n_cls).to(DEV)
    opt = torch.optim.AdamW(list(net.parameters()) + list(head.parameters()), lr=2e-3, weight_decay=1e-3)
    steps = epochs * ((len(y) + 255) // 256)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.1)
    Xt, Xmt, yt = torch.tensor(X, device=DEV), torch.tensor(Xm, device=DEV), torch.tensor(y, device=DEV)
    for ep in range(epochs):
        if not mc.mem_ok():
            raise MemoryError(f'free memory below {mc.MIN_FREE_MB} MB')
        net.train(); perm = torch.randperm(len(yt), device=DEV); tot = 0.0
        for k in range(0, len(perm), 256):
            b = perm[k:k + 256]
            loss = Fn.cross_entropy(head(net(augment(Xt[b], Xmt[b])), yt[b]), yt[b])
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot += float(loss) * len(b)
        if ep % 10 == 9 or ep == epochs - 1:
            log(f'  epoch {ep + 1}/{epochs} loss {tot / len(yt):.3f}')
    return net


@torch.no_grad()
def embed(net, X):
    net.eval(); out = []
    for k in range(0, len(X), 1024):
        out.append(net(torch.tensor(X[k:k + 1024], device=DEV)).cpu().numpy())
    return np.concatenate(out)


def training_set(L, ix, signers_out=(), shuffle=False, seed=0):
    keep = [c for c, (s, cat, g, d) in L.items() if d in mc.TRAIN_OK and g and c in ix and s not in signers_out]
    gids = sorted({L[c][2] for c in keep}); gi = {g: i for i, g in enumerate(gids)}
    y = np.array([gi[L[c][2]] for c in keep])
    if shuffle:
        y = np.random.default_rng(seed).permutation(y)
    return keep, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['cv', 'final']); ap.add_argument('--folds', default='0,1,2,3,4')
    ap.add_argument('--epochs', type=int, default=60); ap.add_argument('--shuffle-labels', action='store_true')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    mc.be_polite()
    if not mc.mem_ok():
        sys.exit(f'not started: only {mc.mem_free_mb()} MB free (need {mc.MIN_FREE_MB})')
    run = f'{mc.OUT}/runs/{time.strftime("%Y%m%d-%H%M%S")}_{a.mode}{"_shuffled" if a.shuffle_labels else ""}{"_" + a.tag if a.tag else ""}'
    os.makedirs(run)
    logf = open(f'{run}/log.txt', 'w')

    def log(m):
        print(m, flush=True); logf.write(m + '\n'); logf.flush()
    clips, ix, X, Xm = load()
    L = mc.labels()
    data_hash = hashlib.sha256(json.dumps(sorted((c, L[c][2]) for c in L if L[c][3] in mc.TRAIN_OK and L[c][2])).encode()).hexdigest()[:16]
    meta = dict(mode=a.mode, epochs=a.epochs, shuffled=a.shuffle_labels, device=DEV, n_feats=len(clips), train_labels_hash=data_hash,
                started=time.strftime('%Y-%m-%d %H:%M:%S'))
    if a.mode == 'final':
        keep, y = training_set(L, ix)
        log(f'final: {len(keep)} training clips, {y.max() + 1} glosses, {DEV}')
        net = train(X[[ix[c] for c in keep]], Xm[[ix[c] for c in keep]], y, a.epochs, log)
        torch.save(net.state_dict(), f'{run}/model.pt')
        np.savez(f'{run}/weights.npz', **{k: v.cpu().numpy() for k, v in net.state_dict().items()
                                          if not k.endswith('num_batches_tracked')})
        E, Em = embed(net, X), embed(net, Xm)
        np.savez(f'{run}/embeddings.npz', clips=np.array(clips), E=E.astype(np.float16), Em=Em.astype(np.float16))
        json.dump(dict(meta, n_train=len(keep)), open(f'{run}/meta.json', 'w'), indent=1)
        # the pipeline runs the model in numpy (matcher_infer.py): it must give the same fingerprints as PyTorch
        import matcher_infer as mi
        m = mi.Matcher(run)
        pick = np.random.default_rng(0).choice(len(X), 50, replace=False)
        diff = max(float(np.abs(m._one(X[i]) - E[i]).max()) for i in pick)
        meta['numpy_vs_torch_maxdiff'] = diff
        json.dump(dict(meta, n_train=len(keep)), open(f'{run}/meta.json', 'w'), indent=1)
        if diff > 1e-3:
            os.rename(run, run + '_REJECTED')
            sys.exit(f'numpy forward pass differs from PyTorch by {diff:.2e} (> 1e-3): model not usable; {run}_REJECTED')
        log(f'numpy = PyTorch on 50 clips (max difference {diff:.1e}); saved {run}'); return
    T = me.tables()
    fo = me.folds({s for t in T.values() for s in t['signer']})
    res = []
    for f in [int(x) for x in a.folds.split(',')]:
        out_s = {s for s, k in fo.items() if k == f}
        keep, y = training_set(L, ix, out_s, a.shuffle_labels, seed=f)
        log(f'fold {f}: signers left out {sorted(out_s)}; {len(keep)} training clips, {y.max() + 1} glosses')
        t0 = time.time()
        net = train(X[[ix[c] for c in keep]], Xm[[ix[c] for c in keep]], y, a.epochs, log, seed=f)
        E, Em = embed(net, X), embed(net, Xm)
        missing = {c for t in T.values() for c in t['clips'] if c not in ix}

        def dist(cat, i, idx, T=T):
            c = T[cat]['clips']
            if c[i] in missing:
                return np.full(len(idx), 9.0)
            q, qm = E[ix[c[i]]], Em[ix[c[i]]]
            R = np.stack([E[ix[c[j]]] if c[j] in ix else np.zeros_like(q) for j in idx])
            return np.minimum(1 - R @ q, 1 - R @ qm)
        rf = me.rank_all(T, dist, only_fold=f, fold_of=fo)
        s = me.summary(rf)
        log(f'fold {f}: top1 {s["top1"]:.3f} top3 {s["top3"]:.3f} (n {s["n"]}, {time.time() - t0:.0f} s)')
        res += rf
        del net; torch.cuda.empty_cache()
    s = me.summary(res)
    if a.shuffle_labels:
        # the label-free level on the same folds: raw features, no network, no labels. Nearest-neighbour matching
        # already scores ~50% from the features alone, so the alarm compares the shuffled model with this level
        # (and with DTW), not with a fixed fraction (2026-12-08 investigation: raw 55%, untrained network 47-49%).
        def unit(A):
            A = A.reshape(len(A), -1); A = A - A.mean(0)
            return A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
        E, Em = unit(X), unit(Xm)
        lf = []
        for f in [int(x) for x in a.folds.split(',')]:
            lf += me.rank_all(T, dist, only_fold=f, fold_of=fo)
        s['label_free'] = me.summary(lf)
        log(f'label-free (raw features): top1 {s["label_free"]["top1"]:.3f} top3 {s["label_free"]["top3"]:.3f}')
    base = json.load(open(f'{mc.OUT}/baseline.json')) if os.path.exists(f'{mc.OUT}/baseline.json') else {}
    json.dump(dict(meta, **s, baseline={k: base.get(k) for k in ('top1', 'top3', 'top5', 'per_fold')}), open(f'{run}/cv.json', 'w'), indent=1)
    log(f'ALL: top1 {s["top1"]:.3f} top3 {s["top3"]:.3f} top5 {s["top5"]:.3f}  |  current matcher: '
        f'top1 {base.get("top1")} top3 {base.get("top3")} top5 {base.get("top5")}  -> {run}')


if __name__ == '__main__':
    try:
        main()
    except MemoryError as e:
        sys.exit(f'STOPPED: {e}; nothing promoted, run again when memory is free')
