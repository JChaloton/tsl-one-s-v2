"""DTW distances for the clips the relabeller has not seen yet: un-renamed segments, "Need processing"
clips, and placeholder (9999) clips.

usage: extra_dist.py OUT_DIR [--workers 5]
Writes:
  work/v2_extra_clips.csv   one row per extra clip: clip, signer, cat, kind, vid, seg, name_gid, status, npz
     kind: segment      un-renamed piece SS_CC_<video>[_<piece>] (recording order = video, piece)
           named        has a gloss ID in its name (Need processing; names with a trailing '_' or ' (2)')
           placeholder  SS_CC_9999[_k]
           other        no usable name ('09', '60', '_2vid' / '_3Vids' multi-sign clips) -> review only
  OUT_DIR/cat_XX.npz        Dr (extra x reference) and Dx (extra x extra) distances, with the clip names.
     References are the 'use' clips of the category, in the same order as audit_v2/pairwise/cat_XX.npz.
Same features and DTW as match_v2.py: D = min(DTW(x, r), DTW(mirror(x), r)). Categories already written are skipped.
"""
import argparse, csv, os, re, time
import numpy as np
from multiprocessing import Pool
import match_v2 as mv

H = mv.H
G = {}


def parse(r):
    c = r['clip']; p = c.split('_')
    d = dict(clip=c, signer=r['signer'], cat='', kind='other', vid='', seg='', name_gid='', status=r['status'], npz=r['npz'])
    if r['status'] == 'placeholder':
        d.update(cat=r['cat'], kind='placeholder', seg=int(p[3]) if len(p) > 3 else 0)
    elif r['status'] == 'need_proc':
        d.update(cat=r['cat'], kind='named', name_gid=r['gid'])
    elif re.fullmatch(r'\d\d_\d\d_\d{4}_?( \(2\))?', c):            # 01_14_0399_ , 01_03_0100 (2)
        d.update(cat=p[1], kind='named', name_gid=re.sub(r'\D', '', p[2])[:4])
    elif re.fullmatch(r'\d\d_\d\d_\d+(_\d+)?', c):
        d.update(cat=p[1], kind='segment', vid=int(p[2]), seg=int(p[3]) if len(p) > 3 else 0)
    return d


def row(i):
    q, qm = G['X'][i]
    R = G['R']
    dr = np.minimum(mv.dtw_many(q, R), mv.dtw_many(qm, R)) if len(R) else np.zeros(0)
    dx = np.minimum(mv.dtw_many(q, G['XX']), mv.dtw_many(qm, G['XX']))
    return i, dr.astype(np.float32), dx.astype(np.float32)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--workers', type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    allrows = list(csv.DictReader(open(f'{H}/work/v2_clips.csv')))
    ex = [parse(r) for r in allrows if r['status'] in ('unnamed', 'need_proc', 'placeholder')]
    with open(f'{H}/work/v2_extra_clips.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(ex[0])); w.writeheader(); w.writerows(ex)
    use = {r['clip']: r for r in allrows if r['status'] == 'use'}
    cats = sorted({d['cat'] for d in ex if d['cat']})
    t0 = time.time()
    for c in cats:
        out = os.path.join(a.out, f'cat_{c}.npz')
        if os.path.exists(out):
            continue
        xs = [d for d in ex if d['cat'] == c]
        with Pool(a.workers) as p:
            XF = p.map(mv.load, xs, chunksize=8)
        keep = [i for i, f in enumerate(XF) if f is not None]
        xs = [xs[i] for i in keep]; XF = [XF[i] for i in keep]
        if not xs:
            continue
        rclips = list(np.load(f'{H}/audit_v2/pairwise/cat_{c}.npz')['clips'])
        with Pool(a.workers) as p:
            RF = p.map(mv.load, [use[k] for k in rclips], chunksize=32)
        G['X'] = XF
        G['R'] = np.array([f[0] for f in RF], np.float32)
        G['XX'] = np.array([f[0] for f in XF], np.float32)
        Dr = np.zeros((len(xs), len(rclips)), np.float32); Dx = np.zeros((len(xs), len(xs)), np.float32)
        with Pool(a.workers) as p:
            for i, dr, dx in p.imap_unordered(row, range(len(xs)), chunksize=4):
                Dr[i] = dr; Dx[i] = dx
        np.savez_compressed(out + '.tmp.npz', Dr=Dr, Dx=Dx, xclips=[d['clip'] for d in xs], rclips=rclips)
        os.replace(out + '.tmp.npz', out)
        print(f'cat {c}: {len(xs)} extra x {len(rclips)} ref, {(time.time() - t0) / 60:.1f} min', flush=True)
    print('done', flush=True)
