"""Link each V1 release clip to its source clip in the Desktop copy, by pose (same signer and category).

The release clips are cropped/re-encoded copies, and some were renamed on the lab PC before publication,
so a Desktop file with the same name is not always the same video. For each signer x category in V1,
compute DTW between every release clip and every Desktop clip of that signer and category (any status,
including un-renamed segments), then solve a one-to-one assignment (Hungarian).

usage: link_release.py OUT.csv
Output: release_clip, desktop_clip, desktop_status, same_name, dist, second_best_dist
"""
import csv, os, sys, collections
import numpy as np
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import match_v2 as mv

H = mv.H
dims = {}
for l in open(f'{H}/work/release_dims.csv'):
    n, w, h = l.strip().split(',')
    dims[n[:-4]] = int(w) / int(h)
desk = list(csv.DictReader(open(f'{H}/work/v2_clips.csv')))
byst = collections.defaultdict(list)
for r in desk:
    p = r['clip'].split('_')
    if len(p) >= 2 and p[0].isdigit() and p[1].isdigit():
        byst[(p[0], p[1])].append(r)
rel = collections.defaultdict(list)
for f in sorted(os.listdir(f'{H}/pose_v1')):
    k = f[:-4]; rel[tuple(k.split('_')[:2])].append(k)


def relfeat(k):
    a = np.load(f'{H}/pose_v1/{k}.npy').astype(np.float32)
    a[:, 1::2] /= dims[k]            # approximate aspect correction (y in shoulder-width units)
    if len(a) < 5 or np.isnan(a[:, 84]).all():
        return None
    return mv.prep(a)


out = []
for key, rks in sorted(rel.items()):
    ds = [r for r in byst.get(key, []) if r['status'] != 'dup']
    if not ds:
        for k in rks:
            out.append(dict(release_clip=k, desktop_clip='', desktop_status='', same_name=0, dist='', second_best_dist=''))
        continue
    RF = [relfeat(k) for k in rks]
    DF = []
    for r in ds:
        a = mv.feats88(os.path.join(H, r['npz']))
        DF.append(mv.prep(a) if len(a) >= 5 and not np.isnan(a[:, 84]).all() else None)
    di = [i for i, f in enumerate(DF) if f is not None]
    Dm = np.full((len(rks), len(ds)), 9.0)
    if di:
        Xd = np.array([DF[i] for i in di])
        for i, f in enumerate(RF):
            if f is not None:
                Dm[i, di] = mv.dtw_many(f, Xd)
    ri, ci = linear_sum_assignment(Dm)
    best = dict(zip(ri, ci))
    for i, k in enumerate(rks):
        row = np.sort(Dm[i])
        j = best.get(i)
        out.append(dict(release_clip=k, desktop_clip=ds[j]['clip'] if j is not None else '',
                        desktop_status=ds[j]['status'] if j is not None else '',
                        same_name=int(j is not None and ds[j]['clip'] == k),
                        dist=round(float(Dm[i, j]), 4) if j is not None else '',
                        second_best_dist=round(float(row[1]), 4) if len(row) > 1 else ''))
    print(key, len(rks), 'release /', len(ds), 'desktop', flush=True)
with open(sys.argv[1], 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
d = np.array([float(r['dist']) for r in out if r['dist'] != ''])
print(f"{len(out)} release clips; linked {len(d)}; same name {sum(r['same_name'] for r in out)}; "
      f"dist median {np.median(d):.3f}, 90% {np.percentile(d, 90):.3f}")
