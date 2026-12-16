"""Full clip-to-clip DTW distance matrix per category, for the alignment relabeller.

usage: pairwise_v2.py OUT_DIR [--workers 5] [--cats 08,25]
Writes OUT_DIR/cat_XX.npz with clips (names), signer, gid, suffix and D (N,N float32), where
D[i, j] = min(DTW(i, j), DTW(mirror(i), j)). Same features and DTW as match_v2.py.
Categories already written are skipped.
"""
import argparse, csv, collections, os, time
import numpy as np
from multiprocessing import Pool
import match_v2 as mv

G = {}


def row(i):
    X, Xm = G['X'], G['Xm']
    return i, np.minimum(mv.dtw_many(X[i], X), mv.dtw_many(Xm[i], X)).astype(np.float32)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--workers', type=int, default=5); ap.add_argument('--cats', default='')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = [r for r in csv.DictReader(open(os.path.join(mv.H, 'work', 'v2_clips.csv'))) if r['status'] == 'use']
    cats = sorted({r['cat'] for r in rows}) if not a.cats else a.cats.split(',')
    # biggest categories first so the ETA is honest
    size = collections.Counter(r['cat'] for r in rows)
    t0 = time.time()
    for c in sorted(cats, key=lambda c: -size[c]):
        out = os.path.join(a.out, f'cat_{c}.npz')
        if os.path.exists(out):
            continue
        rc = [r for r in rows if r['cat'] == c]
        with Pool(a.workers) as p:
            F = p.map(mv.load, rc, chunksize=32)
        keep = [i for i, f in enumerate(F) if f is not None]
        rc = [rc[i] for i in keep]
        G['X'] = np.array([F[i][0] for i in keep], np.float32); G['Xm'] = np.array([F[i][1] for i in keep], np.float32)
        D = np.zeros((len(rc), len(rc)), np.float32)
        with Pool(a.workers) as p:
            for i, d in p.imap_unordered(row, range(len(rc)), chunksize=8):
                D[i] = d
        np.savez_compressed(out + '.tmp.npz', D=D, clips=[r['clip'] for r in rc], signer=[r['signer'] for r in rc],
                            gid=[r['gid'] for r in rc], gloss=[r['gloss'] for r in rc], in_v1=[int(r['in_v1']) for r in rc])
        os.replace(out + '.tmp.npz', out)
        print(f'cat {c}: {len(rc)} clips, {(time.time() - t0) / 60:.1f} min', flush=True)
    print('done', flush=True)
