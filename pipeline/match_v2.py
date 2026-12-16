"""Cross-signer label check for V2 clips .

For every usable clip (work/v2_clips.csv, status 'use'), compare it with all clips of the same category
from OTHER signers (DTW on hand position + hand shape, mirrored for handedness) and rank the category's
glosses by the mean distance of the 3 nearest clips of each gloss.

usage: match_v2.py OUT.csv [--workers 5] [--cats 08,25]
Output columns match the V1 match CSV.
"""
import argparse, csv, collections, os, sys, time
import numpy as np
from multiprocessing import Pool

H = os.path.expanduser('~/tsl-one-s-v2')
T, K = 40, 3


def feats88(npz):
    """npz pose file -> (T, 88) as used for matching: both hands (21x2) and both pose wrists, centred on the
    shoulder midpoint and scaled by shoulder width. x is converted to pixel aspect (x * w/h)."""
    z = np.load(npz)
    asp = float(z['width']) / float(z['height'])
    P = z['pose'][:, :, :2].astype(np.float32); L = z['lh'][:, :, :2].astype(np.float32); R = z['rh'][:, :, :2].astype(np.float32)
    for a in (P, L, R):
        a[..., 0] *= asp
    c = (P[:, 11] + P[:, 12]) / 2
    s = np.linalg.norm(P[:, 11] - P[:, 12], axis=1) + 1e-6
    n = lambda a: (a - c[:, None]) / s[:, None, None]
    f = np.concatenate([n(L).reshape(len(P), -1), n(R).reshape(len(P), -1), n(P[:, [15, 16]]).reshape(len(P), -1)], 1)
    return f[~np.isnan(P[:, 11, 0])]          # frames without a person are dropped (V1 kept NaN rows)


def prep(a, mirror=False):
    a = a.copy()
    if mirror:
        L, R, W = a[:, :42].copy(), a[:, 42:84].copy(), a[:, 84:88].copy()
        a[:, :42], a[:, 42:84] = R, L
        a[:, 84:86], a[:, 86:88] = W[:, 2:4], W[:, 0:2]
        a[:, 0:84:2] *= -1; a[:, 84::2] *= -1
    out = []
    for h, w in ((slice(0, 42), slice(84, 86)), (slice(42, 84), slice(86, 88))):
        Hh = a[:, h].reshape(len(a), 21, 2)
        wr = a[:, w]
        pres = ~np.isnan(Hh[:, 0, 0])
        shape = Hh - Hh[:, :1]
        sc = np.linalg.norm(shape[:, 9], axis=1, keepdims=True)
        shape = shape / np.where(sc > 1e-6, sc, 1)[:, :, None]
        shape[~pres] = 0
        pos = np.where(pres[:, None], Hh[:, 0], wr)
        out += [pos * 2.0, shape.reshape(len(a), -1) * 0.35]
    f = np.nan_to_num(np.concatenate(out, 1))
    y = np.nanmin(np.stack([a[:, 85], a[:, 87]], 1), 1)
    y = np.nan_to_num(y, nan=np.nanmax(y) if np.isfinite(y).any() else 0)
    thr = np.percentile(y, 85)
    act = np.where(y < thr - 0.05 * (thr - y.min() + 1e-6))[0]
    if len(act) >= 5:
        f = f[act[0]:act[-1] + 1]
    idx = np.linspace(0, len(f) - 1, T)
    return np.stack([np.interp(idx, np.arange(len(f)), f[:, j]) for j in range(f.shape[1])], 1)


def dtw_many(q, R):
    C = (q ** 2).sum(-1)[None, :, None] + (R ** 2).sum(-1)[:, None, :] - 2 * np.einsum('td,nsd->nts', q, R)
    C = np.sqrt(np.maximum(C, 0))
    N = len(R); D = np.full((N, T + 1, T + 1), np.inf); D[:, 0, 0] = 0
    band = T // 4
    for i in range(1, T + 1):
        lo, hi = max(1, i - band), min(T, i + band)
        for j in range(lo, hi + 1):
            D[:, i, j] = C[:, i - 1, j - 1] + np.minimum(np.minimum(D[:, i - 1, j], D[:, i, j - 1]), D[:, i - 1, j - 1])
    return D[:, T, T] / (2 * T)


G = {}


def load(r):
    a = feats88(os.path.join(H, r['npz']))
    if len(a) < 5 or np.isnan(a[:, 84]).all():
        return None
    return prep(a), prep(a, True)


def init(X, Xm, meta):
    G.update(X=X, Xm=Xm, meta=meta)


def query(qi):
    X, Xm, meta = G['X'], G['Xm'], G['meta']
    s, c, g = meta[qi]['signer'], meta[qi]['cat'], meta[qi]['gid']
    others = np.array([i for i in G['bycat'][c] if meta[i]['signer'] != s]) if 'bycat' in G else None
    if others is None:
        G['bycat'] = collections.defaultdict(list)
        for i, m in enumerate(meta):
            G['bycat'][m['cat']].append(i)
        others = np.array([i for i in G['bycat'][c] if meta[i]['signer'] != s])
    if len(others) == 0:
        return None
    d = np.minimum(dtw_many(X[qi], X[others]), dtw_many(Xm[qi], X[others]))
    per = collections.defaultdict(list)
    for oi, dd in zip(others, d):
        per[meta[oi]['gid']].append(dd)
    score = {gg: np.mean(sorted(v)[:K]) for gg, v in per.items()}
    order = sorted(score, key=score.get)
    rank = order.index(g) + 1 if g in score else -1
    m = meta[qi]
    return dict(video=m['clip'], signer=s, cat=c, label=g, label_gloss=m['gloss'], pred=order[0],
                pred_gloss=G['gl'].get(order[0], ''), rank=rank, d_label=round(float(score.get(g, np.nan)), 4),
                d_pred=round(float(score[order[0]]), 4), top3='/'.join(order[:3]), n_other_signers_label=len(
                    {meta[i]['signer'] for i in others if meta[i]['gid'] == g}), in_v1=m['in_v1'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--workers', type=int, default=5); ap.add_argument('--cats', default='')
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(os.path.join(H, 'work', 'v2_clips.csv'))) if r['status'] == 'use']
    if a.cats:
        rows = [r for r in rows if r['cat'] in a.cats.split(',')]
    t0 = time.time()
    with Pool(a.workers) as p:
        F = p.map(load, rows, chunksize=64)
    keep = [i for i, f in enumerate(F) if f is not None]
    print(f'{len(rows)} clips, {len(rows) - len(keep)} without usable pose; features in {time.time() - t0:.0f}s', flush=True)
    meta = [rows[i] for i in keep]
    X = np.array([F[i][0] for i in keep], np.float32); Xm = np.array([F[i][1] for i in keep], np.float32)
    del F
    G.update(gl={r['gid']: r['gloss'] for r in rows})
    out, done = [], 0
    # fork after X is built so workers share it copy-on-write
    G.update(X=X, Xm=Xm, meta=meta)
    order = sorted(range(len(meta)), key=lambda i: meta[i]['cat'])
    with Pool(a.workers) as p:
        for res in p.imap_unordered(query, order, chunksize=16):
            done += 1
            if res:
                out.append(res)
            if done % 1000 == 0:
                el = time.time() - t0
                print(f'{done}/{len(meta)} matched, {el / 60:.1f} min', flush=True)
    out.sort(key=lambda r: r['video'])
    with open(a.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    r1 = np.mean([r['rank'] == 1 for r in out]); r3 = np.mean([1 <= r['rank'] <= 3 for r in out])
    print(f'clips={len(out)} top1={r1:.3f} top3={r3:.3f} time={(time.time() - t0) / 60:.1f} min')
    for c in sorted({r['cat'] for r in out}):
        rc = [r for r in out if r['cat'] == c]
        print(f'  cat {c}: {len(rc)} clips top1={np.mean([r["rank"] == 1 for r in rc]):.2f}')
