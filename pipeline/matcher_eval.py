"""Measure a pose matcher on signers it has not seen, the same way for the current (DTW) and the learned matcher.

usage: matcher_eval.py baseline           the current matcher (distances in audit_v2/pairwise/cat_*.npz)
       (the learned matcher is measured by matcher_train.py with the same functions)

Protocol (fixed, so numbers are comparable between runs and models):
  test clips   clips in a category's pairwise table whose label is GOLD (your decisions 'reviewed', and V1 clips
               'v1_link'): confirmed by a person or the published release, never by a matcher. The aligner's 'keep'
               and 'auto' labels are left out of the test because the current matcher's distances helped make them.
  references   every other clip of the category with a TRAIN_OK label, from OTHER signers only
  score        per gloss: mean distance of its 3 nearest references (as split_long.gloss_scores); rank of the true
               gloss among the category's glosses that have a reference
  folds        signers in 5 fixed groups (FOLDS); the learned matcher is trained without the group it is tested on
Reports top-1 / top-3 / top-5 overall and per fold.
"""
import collections, glob, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matcher_common as mc

NFOLD = 5


def folds(signers):
    s = sorted(signers)
    return {x: i % NFOLD for i, x in enumerate(s)}


def tables():
    """per category: clips, signer, labels (gid or ''), gold mask, ref mask, D"""
    L = mc.labels()
    out = {}
    for p in sorted(glob.glob(f'{mc.H}/audit_v2/pairwise/cat_*.npz')):
        z = np.load(p)
        clips = [str(c) for c in z['clips']]
        lab = np.array([L.get(c, ('', '', '', ''))[2] if L.get(c, ('', '', '', ''))[3] in mc.TRAIN_OK else '' for c in clips])
        gold = np.array([L.get(c, ('', '', '', ''))[3] in mc.GOLD and bool(L[c][2]) for c in clips])
        out[p[-6:-4]] = dict(clips=clips, signer=np.array([str(s) for s in z['signer']]), lab=lab, gold=gold,
                             ref=lab != '', D=z['D'])
    return out


def rank_all(T, dist_fn, only_fold=None, fold_of=None):
    """dist_fn(cat, i, idx) -> distances from test clip i to clips idx of that category. -> list of (fold, rank)"""
    res = []
    for cat, t in T.items():
        for i in np.where(t['gold'])[0]:
            f = fold_of[t['signer'][i]]
            if only_fold is not None and f != only_fold:
                continue
            idx = np.where(t['ref'] & (t['signer'] != t['signer'][i]))[0]
            idx = idx[idx != i]
            if not len(idx):
                continue
            d = dist_fn(cat, i, idx)
            by = collections.defaultdict(list)
            for j, x in zip(idx, d):
                by[t['lab'][j]].append(x)
            sc = {g: float(np.mean(sorted(v)[:3])) for g, v in by.items()}
            true = t['lab'][i]
            if true not in sc:
                res.append((f, 999)); continue                  # no reference of the true gloss: cannot be found
            r = 1 + sum(1 for g, v in sc.items() if v < sc[true])
            res.append((f, r))
    return res


def summary(res):
    r = np.array([x[1] for x in res])
    s = dict(n=len(r), top1=round(float((r <= 1).mean()), 4), top3=round(float((r <= 3).mean()), 4),
             top5=round(float((r <= 5).mean()), 4), no_ref=int((r == 999).sum()))
    s['per_fold'] = {}
    for f in sorted({x[0] for x in res}):
        rf = np.array([x[1] for x in res if x[0] == f])
        s['per_fold'][f] = dict(n=len(rf), top1=round(float((rf <= 1).mean()), 4), top3=round(float((rf <= 3).mean()), 4))
    return s


def baseline():
    mc.be_polite()
    T = tables()
    fo = folds({s for t in T.values() for s in t['signer']})
    res = rank_all(T, lambda cat, i, idx: T[cat]['D'][i, idx], fold_of=fo)
    s = summary(res)
    os.makedirs(mc.OUT, exist_ok=True)
    json.dump(dict(method='dtw (current)', **s), open(f'{mc.OUT}/baseline.json', 'w'), indent=1)
    print(json.dumps(s, indent=1))


if __name__ == '__main__':
    if sys.argv[1:] == ['baseline']:
        baseline()
    else:
        print(__doc__)
