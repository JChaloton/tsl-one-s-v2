"""Second check of the splits saved in the review tool (review/splits.csv), before they go into the manifest.

usage: validate_splits.py [--workers 5]
Writes work/split_check.csv (one row per saved piece) and prints a summary. Run it after every review session; it
changes nothing.

Checks, per piece (the review tool checks the first four too; they are repeated here on the saved file):
  geometry     inside the clip, no overlap, at least 6 frames
  label        a gloss of the clip's category, or junk
  source       the source video is unchanged since the split was saved (same size and time)
  duplicate    the same gloss twice in one clip, or a gloss the signer already has in another clip
               (confirmed label, or the latest review decision)
  match        the cross-signer matcher, run again on the FINAL frames, ranks the chosen gloss; rank > 5 = look again
  length       the piece is far shorter or longer than the category's median
And per clip: every long clip has a decision (split, M, J, a gloss or unsure); the latest decision for a split clip is
'split' (a later single-label decision overrides the split and is reported).
"""
import argparse, collections, csv, json, os, sys
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import split_long as sl

H = sl.H
OUT = f'{H}/work/split_check.csv'


def latest(path):
    out = {}
    if os.path.exists(path):
        for r in csv.DictReader(open(path)):
            out[r['clip']] = r
    return out


def check_clip(c):
    T = sl.G['T']; s = sl.G['S'][c]; r = T['clips'][c]; cat = r['cat']; med = T['med'].get(cat, 66)
    pcs = json.loads(s['pieces']); n = int(s['n_frames'])
    gb = set(T['glist'][cat])
    Z = sl.load_pose(r['npz'])
    rows, prev, seen = [], -1, {}
    sig_ok = sl.source_sig(c) == s['sig']
    for k, p in enumerate(pcs, 1):
        a, b, g = int(p['start']), int(p['end']), p['gid']
        prob = []
        if not sig_ok:
            prob.append('source video changed since the split was saved')
        if not (0 <= a <= b < n) or len(Z['pose']) != n:
            prob.append('outside the clip')
        if a <= prev:
            prob.append('overlaps the previous piece')
        if b - a + 1 < 6:
            prob.append('shorter than 6 frames')
        if g != 'junk' and g not in gb:
            prob.append('not a gloss of this category')
        if g != 'junk' and g in seen:
            prob.append(f'same gloss as piece {seen[g]}')
        rank, others = '', []
        if g != 'junk':
            seen[g] = k
            F = sl.feats(Z, a, b + 1)
            sc = sl.gloss_scores(F, r['signer']) if F is not None else {}
            rank = sl.rank_of(sc, g) if sc else ''
            if rank == '' or rank > 5:
                prob.append(f'matcher rank of the chosen gloss is {rank or "n/a"} (> 5): look again')
            others = sl.G['own'].get((r['signer'], cat, g), [])
            others = [o for o in others if o != c]
            if others:
                prob.append(f'signer already has {g} in {", ".join(others)}')
        L = b - a + 1
        if L < sl.SHORT_X * med or L > sl.LONG_PIECE_X * med:
            prob.append(f'length {L} vs category median {med:.0f}')
        prev = b
        rows.append(dict(clip=c, piece=k, start=a, end=b, gid=g, how=p.get('how', ''), rank=rank, reviewer=s['reviewer'],
                         saved=s['time'], ok=int(not prob), problems='; '.join(prob)))
    return rows


def init(T, X, Xm, meta, S, own):
    import matcher_infer as mi
    sl.G.update(T=T, X=X, Xm=Xm, meta=meta, S=S, own=own, matcher=mi.active())   # learned matcher if promoted


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--dir', default=f'{H}/review', help='folder with splits.csv and decisions.csv (default: review/)')
    a = ap.parse_args()
    clips, lab, ext, med, gname, glist = sl.read_tables()
    T = dict(clips=clips, lab=lab, ext=ext, med=med, gname=gname, glist=glist)
    S = latest(f'{a.dir}/splits.csv'); Dc = latest(f'{a.dir}/decisions.csv')
    # labels the signer already has: confirmed labels, overridden by the latest review decision
    own = collections.defaultdict(list)
    for c in set(lab) | set(ext):
        g = Dc[c]['choice'] if c in Dc else sl.cur_label(c, lab, ext)[0]
        x = lab.get(c) or ext.get(c)
        if g and g not in ('multi', 'junk', 'unsure', 'split'):
            own[(x['signer'], x['cat'], g)].append(c)
    for c, s in S.items():
        for p in json.loads(s['pieces']):
            if p['gid'] != 'junk':
                own[(clips[c]['signer'], clips[c]['cat'], p['gid'])].append(c)
    rows = []
    for cat in sorted({clips[c]['cat'] for c in S}):
        X, Xm, meta = sl.build_refs(cat, clips, lab, med)
        with Pool(a.workers, initializer=init, initargs=(T, X, Xm, meta, S, own)) as p:
            for rr in p.imap_unordered(check_clip, [c for c in S if clips[c]['cat'] == cat]):
                rows += rr
    rows.sort(key=lambda r: (r['clip'], r['piece']))
    clip_probs = []
    for c in S:
        if Dc.get(c, {}).get('choice') != 'split':
            clip_probs.append(f'{c}: a later decision ({Dc.get(c, {}).get("choice")}) overrides the saved split')
    longs = [c for c, r in clips.items() if sl.is_long(r, med)]
    undecided = [c for c in longs if c not in Dc]
    with open(OUT, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['clip', 'piece', 'start', 'end', 'gid', 'how', 'rank', 'reviewer', 'saved', 'ok', 'problems'])
        w.writeheader(); w.writerows(rows)
    bad = [r for r in rows if not r['ok']]
    print(f'{len(S)} split clips, {len(rows)} pieces ({sum(r["gid"] == "junk" for r in rows)} junk); '
          f'{len(bad)} pieces with problems -> {OUT}')
    print(f'long clips: {len(longs)}; decided {len(longs) - len(undecided)}; not decided yet {len(undecided)}; '
          f'split {sum(1 for c in longs if Dc.get(c, {}).get("choice") == "split")}; '
          f'M (re-cut from original) {sum(1 for c in longs if Dc.get(c, {}).get("choice") == "multi")}')
    for p in clip_probs:
        print('  !', p)
    for r in bad[:30]:
        print(f'  ! {r["clip"]} piece {r["piece"]} ({r["start"]}-{r["end"]}, {r["gid"]}): {r["problems"]}')
