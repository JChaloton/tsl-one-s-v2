"""Propose how to split long (several-sign) processed clips into one-sign pieces, with checks at every step.

usage: split_long.py [--workers 5] [--cats 17,25] [--clips 01_17_0514,...] [--selftest-only] [--no-selftest]
Writes work/split_proposals.json (read by the review tool's Trim panel) and work/split_selftest.json.

Why so many checks: the first version of the dataset went wrong in two ways, (a) labels were given by position in
the recording, so one skipped or repeated gloss shifted every later label, and (b) the cutter merged signs. So here:
  * A piece is never labelled by position alone. The position in the gloss sequence (from the aligner) is only a
    hint, and it is pre-selected only when ALL of these hold: the number of pieces equals the number of glosses the
    aligner says are missing at this point, the cross-signer matcher ranks the sequence gloss in its top 3 for EVERY piece of the clip (all or nothing),
    and no shifted reading of the sequence (one gloss earlier or later) fits the pieces better. Otherwise the
    reviewer has to choose; nothing is pre-selected.
  * Cuts are made only where the hands are back at rest. A split inside a movement (hands did not come down) is
    marked, and so is a sign that touches the start or end of the clip (it may be cut off).
  * Every piece is length-checked against the category, its hand tracking is checked, and the gloss is checked
    against the signer's other clips (a duplicate means a retake or a wrong label).
  * The video's frame count must match the pose file, or the Trim panel refuses to use the proposal (a mismatch
    would put every cut in the wrong place).
  * Each proposal stores the source video's size and time; the server refuses a saved split if the video changed.
  * A self-test runs the same splitter on joined runs of clips whose labels are already confirmed, so we know how
    often it miscounts, where its cuts land, and how often a shifted sequence would wrongly look right.
"""
import argparse, collections, csv, json, os, random, statistics, subprocess, sys, time
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import match_v2 as mv

H = os.path.expanduser('~/tsl-one-s-v2')
LINK = f'{H}/work/linkdir_all'
OUT = f'{H}/work/split_proposals.json'
SELF = f'{H}/work/split_selftest.json'
VERSION = 2

# --- parameters (shoulder-width units for heights, frames for times at ~30 fps) ---
LONG_X, LONG_MIN = 3, 250   # 'long' clip: > 3x category median and > 250 frames (same rule as review/build_review.py)
UP, DOWN = 0.35, 0.20       # hysteresis: a movement starts above UP and ends below DOWN
PAUSE_MIN = 5               # frames at rest needed to separate two signs
MIN_SIGN = 10               # shorter movements are ignored (and reported)
PAD = 4                     # frames of rest kept before and after a sign (never more than half the pause)
DIP_X = 2.0                 # a piece longer than DIP_X x category median is searched for a dip (hands half down)
DIP_FRAC = 0.5              # dip = height below DIP_FRAC x the piece's typical height
SHORT_X, LONG_PIECE_X = 0.35, 2.0
REF_OK = ('keep', 'v1_link', 'auto', 'reviewed')   # 'reviewed' = the reviewer's own label (finalize_v2.py)
AGREE_RANK = 3


# ---------------------------------------------------------------- data
def read_tables():
    clips = {r['clip']: r for r in csv.DictReader(open(f'{H}/work/v2_clips.csv'))}
    for r in clips.values():                  # unnamed pieces have no cat column: take it from the file name
        p = r['clip'].split('_')              # (same rule as review/build_review.py)
        r['cat'] = r['cat'] or (p[1] if len(p) > 1 else '')
    lab = {r['clip']: r for r in csv.DictReader(open(f'{H}/work/v2_labels.csv'))}
    ext = {r['clip']: r for r in csv.DictReader(open(f'{H}/work/v2_extra_labels.csv'))}
    bycat = collections.defaultdict(list)
    for r in clips.values():
        if r['n_frames'] and r['status'] != 'dup' and r['cat']:
            bycat[r['cat']].append(int(r['n_frames']))
    med = {c: statistics.median(v) for c, v in bycat.items()}
    gname = {(r['cat'], r['name_gid']): r['name_gloss'] for r in lab.values()}
    glist = collections.defaultdict(list)
    for (c, g) in sorted(gname):
        glist[c].append(g)
    return clips, lab, ext, med, gname, glist


def is_long(r, med):
    return bool(r['n_frames']) and r['status'] != 'dup' and int(r['n_frames']) > max(LONG_MIN, LONG_X * med.get(r['cat'], 66))


def cur_label(c, lab, ext):
    """(gid, how) of any clip: confirmed label, else the proposal / name still in review."""
    if c in lab:
        r = lab[c]
        if r['final_gid']:
            return r['final_gid'], r['decision']
        return r['proposed_gid'] or r['name_gid'], 'in review'
    r = ext.get(c, {})
    if r.get('final_gid'):
        return r['final_gid'], r['decision']
    return r.get('proposed_gid') or '', 'in review'


def load_pose(npz):
    z = np.load(f'{H}/{npz}')
    return {k: z[k] for k in ('pose', 'lh', 'rh')} | dict(fps=float(z['fps']) or 29.97, w=int(z['width']),
                                                          h=int(z['height']), n=int(z['n_frames']))


def feats(Z, lo=0, hi=None):
    """matcher features (match_v2.feats88 + prep) for frames [lo, hi) of a loaded pose."""
    hi = len(Z['pose']) if hi is None else hi
    asp = Z['w'] / Z['h']
    P = Z['pose'][lo:hi, :, :2].astype(np.float32); L = Z['lh'][lo:hi, :, :2].astype(np.float32)
    R = Z['rh'][lo:hi, :, :2].astype(np.float32)
    for a in (P, L, R):
        a[..., 0] *= asp
    c = (P[:, 11] + P[:, 12]) / 2
    s = np.linalg.norm(P[:, 11] - P[:, 12], axis=1) + 1e-6
    n = lambda a: (a - c[:, None]) / s[:, None, None]
    f = np.concatenate([n(L).reshape(len(P), -1), n(R).reshape(len(P), -1), n(P[:, [15, 16]]).reshape(len(P), -1)], 1)
    f = f[~np.isnan(P[:, 11, 0])]
    if len(f) < 5 or np.isnan(f[:, 84]).all():
        return None
    return mv.prep(f), mv.prep(f, True)


def height(Z):
    """higher wrist above its resting height, in shoulder widths (0 = at rest)."""
    P = Z['pose'][:, :, :2].astype(np.float32)
    s = np.linalg.norm((P[:, 11] - P[:, 12]) * [Z['w'] / Z['h'], 1], axis=1) + 1e-6
    sh = (P[:, 11, 1] + P[:, 12, 1]) / 2
    y = (np.fmin(P[:, 15, 1], P[:, 16, 1]) - sh) / s
    if not np.isfinite(y).any():
        return np.zeros(len(P)), np.nan
    rest = np.nanpercentile(y, 90)
    hgt = rest - y
    return np.nan_to_num(hgt, nan=0.0), float(rest)


# ---------------------------------------------------------------- segmentation
def segment(hgt, med, n):
    """-> pieces [(start, end_inclusive, flags)], clip flags. Cuts only where hands rest >= PAUSE_MIN frames."""
    flags = []
    act = np.zeros(n, bool); on = False
    for i, v in enumerate(hgt):
        on = v > UP if not on else v > DOWN
        act[i] = on
    runs = []
    i = 0
    while i < n:
        if act[i]:
            j = i
            while j + 1 < n and act[j + 1]:
                j += 1
            runs.append([i, j]); i = j + 1
        else:
            i += 1
    # join runs separated by a pause shorter than PAUSE_MIN (not a real rest)
    joined = []
    for r in runs:
        if joined and r[0] - joined[-1][1] - 1 < PAUSE_MIN:
            joined[-1][1] = r[1]
        else:
            joined.append(r)
    tiny = [r for r in joined if r[1] - r[0] + 1 < MIN_SIGN]
    if tiny:
        flags.append(f'{len(tiny)} short movement(s) ignored (frames {", ".join(f"{a}-{b}" for a, b in tiny)})')
    joined = [r for r in joined if r[1] - r[0] + 1 >= MIN_SIGN]
    # long runs: look for a dip where the hands come half way down
    out = []
    for a, b in joined:
        seg = [[a, b, []]]
        if b - a + 1 > DIP_X * med:
            typ = np.percentile(hgt[a:b + 1], 75)
            low = hgt[a:b + 1] < DIP_FRAC * typ
            k = a + MIN_SIGN
            cuts = []
            while k < b - MIN_SIGN:
                if low[k - a]:
                    e = k
                    while e < b - MIN_SIGN and low[e - a]:
                        e += 1
                    if e - k >= 3:
                        cuts.append((k + e) // 2)
                    k = e
                k += 1
            if cuts:
                seg, s0 = [], a
                for c in cuts:
                    seg.append([s0, c, ['split inside a movement (hands only half down): check the cut']]); s0 = c + 1
                seg.append([s0, b, ['split inside a movement (hands only half down): check the cut']])
        out += seg
    # pad into the rest on each side, never past half of the pause
    pieces = []
    for k, (a, b, f) in enumerate(out):
        lo_lim = 0 if k == 0 else (out[k - 1][1] + a) // 2 + 1
        hi_lim = n - 1 if k == len(out) - 1 else (b + out[k + 1][0]) // 2
        s, e = max(lo_lim, a - PAD), min(hi_lim, b + PAD)
        f = list(f)
        if a <= PAUSE_MIN + PAD and hgt[0] > 0.1:
            f.append('the sign is already moving at the first frame: it may be cut off at the start')
        if b >= n - 1 - PAUSE_MIN - PAD and hgt[-1] > 0.1:
            f.append('the sign is still moving at the last frame: it may be cut off at the end')
        L = e - s + 1
        if L < SHORT_X * med:
            f.append(f'short for this category ({L} frames, median {med:.0f}): a fragment?')
        if L > LONG_PIECE_X * med:
            f.append(f'long for this category ({L} frames, median {med:.0f}): may still hold two signs')
        pieces.append([int(s), int(e), f])
    rest_frac = float((hgt < DOWN).mean())
    if rest_frac < 0.15:
        flags.append(f'hands are at rest in only {rest_frac:.0%} of the clip: the rest height may be wrong')
    return pieces, flags


def hand_track_flags(Z, s, e, hgt):
    a = np.arange(s, e + 1)
    act = a[hgt[s:e + 1] > UP]
    if not len(act):
        return []
    lh = ~np.isnan(Z['lh'][act, 0, 0].astype(float)); rh = ~np.isnan(Z['rh'][act, 0, 0].astype(float))
    seen = (lh | rh).mean()
    return [f'hands tracked in only {seen:.0%} of the moving frames: matching is unreliable'] if seen < 0.6 else []


# ---------------------------------------------------------------- matching
G = {}


def build_refs(cat, clips, lab, med):
    rows = [r for r in clips.values() if r['cat'] == cat and r['status'] == 'use' and r['clip'] in lab
            and lab[r['clip']]['decision'] in REF_OK and lab[r['clip']]['final_gid'] and not is_long(r, med)]
    X, Xm, meta = [], [], []
    for r in rows:
        f = mv.load(r)
        if f is not None:
            X.append(f[0]); Xm.append(f[1]); meta.append((r['clip'], lab[r['clip']]['signer'], lab[r['clip']]['final_gid']))
    return np.array(X, np.float32), np.array(Xm, np.float32), meta


def gloss_scores(F, signer):
    """-> {gid: (mean of 3 nearest other-signer distances, nearest ref clip)}"""
    X, meta = G['X'], G['meta']
    oth = np.array([i for i, m in enumerate(meta) if m[1] != signer])
    if not len(oth):
        return {}
    M = G.get('matcher')                       # the promoted learned matcher, set only by callers that use ranks
    if M is not None:                          # (raw_verdict, validate_splits); None = DTW as before
        if G.get('_emb_for') is not X:         # reference fingerprints, once per reference set
            G['_emb'] = M.refs(X, G['Xm'], meta); G['_emb_for'] = X
        e, em = M.embed(F)
        R = G['_emb'][oth]
        d = np.minimum(1 - R @ e, 1 - R @ em)
    else:
        d = np.minimum(mv.dtw_many(F[0], X[oth]), mv.dtw_many(F[1], X[oth]))
    per = collections.defaultdict(list)
    for i, dd in zip(oth, d):
        per[meta[i][2]].append((float(dd), meta[i][0]))
    out = {}
    for g, v in per.items():
        v.sort()
        out[g] = (float(np.mean([x for x, _ in v[:3]])), v[0][1])
    return out


def preselect(S, seq, gl):
    """the pre-selection rule. -> ([gid or '' per piece], note). A gloss is pre-selected only if a sequence is
    given for exactly these pieces, no shifted reading (-2..+2) fits better, and the matcher ranks it top AGREE_RANK."""
    if not seq or len(seq) != len(S) or not all(S) or seq[0] not in gl:
        return [''] * len(S), ''
    i0 = gl.index(seq[0])

    def cost(off):
        tot = 0
        for k, sc in enumerate(S):
            j = i0 + k + off
            if not 0 <= j < len(gl) or gl[j] not in sc:
                return None
            tot += np.log(sc[gl[j]][0] / min(v[0] for v in sc.values()))
        return tot
    c0 = cost(0)
    for off in (-2, -1, 1, 2):
        co = cost(off)
        if co is not None and c0 is not None and co < c0:
            return [''] * len(S), f'the sequence shifted by {off:+d} gloss(es) fits the pieces better than the aligner\'s: possible numbering shift'
    # all or nothing: if the matcher doubts any piece, the whole reading is doubtful (a shifted sequence often
    # still fits a few pieces by chance), so nothing in the clip is pre-selected
    if all(rank_of(sc, g) <= AGREE_RANK for g, sc in zip(seq, S)):
        return list(seq), ''
    return [''] * len(S), 'the matcher does not confirm every gloss of the sequence'


def rank_of(sc, g):
    order = sorted(sc, key=lambda k: sc[k][0])
    return order.index(g) + 1 if g in sc else 999


# ---------------------------------------------------------------- per clip
def video_frames(clip):
    p = f'{LINK}/{clip}.mp4'
    try:
        r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'stream=nb_frames',
                            '-of', 'csv=p=0', p], capture_output=True, text=True, timeout=30)
        return int(r.stdout.strip().split(',')[0])
    except Exception:
        return -1


def source_sig(clip):
    st = os.stat(os.path.realpath(f'{LINK}/{clip}.mp4'))
    return f'{st.st_size}:{int(st.st_mtime)}'


def expected_seq(c, T):
    """glosses the aligner leaves for this clip: from its proposed gloss up to the next clip's proposed gloss."""
    clips, lab, glist = T['clips'], T['lab'], T['glist']
    r = lab.get(c)
    if not r or not r['proposed_gid'] or r['proposed_gid'] not in glist[r['cat']]:
        return None, 'no aligner proposal for this clip'
    gl = glist[r['cat']]
    take = sorted((x for x in lab.values() if x['signer'] == r['signer'] and x['cat'] == r['cat']),
                  key=lambda x: (x['name_gid'], int(x['clip'].split('_')[3]) if len(x['clip'].split('_')) > 3 and x['clip'].split('_')[3].isdigit() else 0, x['clip']))
    k = [x['clip'] for x in take].index(c)
    i = gl.index(r['proposed_gid'])
    for nx in take[k + 1:]:
        if nx['proposed_gid'] in gl and gl.index(nx['proposed_gid']) > i:
            return gl[i:gl.index(nx['proposed_gid'])], f'from the aligner: {r["proposed_gid"]} up to the next clip {nx["clip"]} ({nx["proposed_gid"]})'
        if nx['proposed_gid'] in gl:
            return None, f'next clip {nx["clip"]} is proposed an earlier gloss ({nx["proposed_gid"]}): order unclear'
    return None, 'last clip of the take: the end of its sequence is unknown'


def propose(c):
    T = G['T']
    r = T['clips'][c]; cat = r['cat']; med = T['med'].get(cat, 66)
    Z = load_pose(r['npz'])
    n = len(Z['pose'])
    res = dict(clip=c, signer=r['signer'], cat=cat, n_frames=n, fps=Z['fps'], cat_median=int(med), flags=[], pieces=[],
               sig=source_sig(c), version=VERSION)
    vf = video_frames(c)
    res['video_frames'] = vf
    if vf != n:
        res['flags'].append(f'BLOCK: the video has {vf} frames but the pose file has {n}: cuts would land in the wrong place')
        res['blocked'] = True
    hgt, rest = height(Z)
    res['activity'] = [round(float(v), 2) for v in hgt]
    pieces, fl = segment(hgt, med, n)
    res['flags'] += fl
    seq, seq_how = expected_seq(c, T)
    res['seq'] = seq or []; res['seq_how'] = seq_how
    if seq is not None and len(seq) != len(pieces):
        res['flags'].append(f'the aligner expects {len(seq)} sign(s) here ({", ".join(seq)}) but {len(pieces)} were found: '
                            'check for merged, split or extra movements; nothing is pre-selected')
    # match every piece
    S = []
    for s, e, f in pieces:
        F = feats(Z, s, e + 1)
        sc = gloss_scores(F, r['signer']) if F is not None else {}
        S.append(sc)
        f += hand_track_flags(Z, s, e, hgt)
    use_seq = seq is not None and len(seq) == len(pieces)
    pre_all, shift_note = preselect(S, seq if use_seq else None, T['glist'][cat])
    if shift_note:
        res['flags'].append(shift_note + '; nothing is pre-selected')
    if not pieces:
        res['flags'].append('no sign movement found (hands never rise clearly): check the clip by eye; split by hand with "Add piece here", or mark it J or M')
    own = collections.defaultdict(list)
    for x in list(T['lab'].values()) + list(T['ext'].values()):
        if x['signer'] == r['signer'] and x['cat'] == cat and x['clip'] != c:
            g, how = cur_label(x['clip'], T['lab'], T['ext'])
            if g:
                own[g].append(f'{x["clip"]} ({how})')
    for k, ((s, e, f), sc) in enumerate(zip(pieces, S)):
        order = sorted(sc, key=lambda g: sc[g][0])
        best = sc[order[0]][0] if order else 1
        cands = []
        sg = seq[k] if use_seq else None
        for g in ([sg] if sg else []) + order[:5] + [x for x in (seq or []) if x != sg]:
            if g and g not in [x['gid'] for x in cands]:
                rk = rank_of(sc, g)
                tags = []
                if g == sg:
                    tags.append('sequence')
                elif seq and g in seq:
                    tags.append('expected nearby')
                if rk <= 5:
                    tags.append(f'match #{rk}')
                if g in own:
                    tags.append('signer already has it')
                cands.append(dict(gid=g, gloss=T['gname'].get((cat, g), ''), rank=rk,
                                  dist=round(float(np.log(sc[g][0] / best)), 3) if g in sc else None,
                                  ref=sc[g][1] if g in sc else None, tags=tags, dup=own.get(g, [])))
            if len(cands) >= 8:
                break
        pre = pre_all[k]
        if sg and not pre:
            f.append(f'the sequence says {sg} {T["gname"].get((cat, sg), "")} but the matcher ranks it #{rank_of(sc, sg)}: choose by eye')
        if not sc:
            f.append('no usable pose for matching')
        if pre and pre in own:
            f.append(f'signer {r["signer"]} already has {pre} in {", ".join(own[pre])}: retake or wrong label?')
        res['pieces'].append(dict(start=s, end=e, flags=f, preselect=pre, candidates=cands))
    if not use_seq:
        res['flags'].append('no gloss is pre-selected for this clip: choose each piece by eye')
    return res


def init(T, X, Xm, meta):
    G.update(T=T, X=X, Xm=Xm, meta=meta)


# ---------------------------------------------------------------- self-test on joined confirmed clips
def selftest_case(case):
    """case: list of (clip, gid). Join their poses and run the splitter blind."""
    T = G['T']
    Zs = [load_pose(T['clips'][c]['npz']) for c, _ in case]
    if len({(z['w'], z['h']) for z in Zs}) > 1:
        return None
    Z = dict(pose=np.concatenate([z['pose'] for z in Zs]), lh=np.concatenate([z['lh'] for z in Zs]),
             rh=np.concatenate([z['rh'] for z in Zs]), fps=Zs[0]['fps'], w=Zs[0]['w'], h=Zs[0]['h'])
    n = len(Z['pose']); cat = T['clips'][case[0][0]]['cat']; med = T['med'].get(cat, 66)
    hgt, _ = height(Z)
    pieces, _ = segment(hgt, med, n)
    bounds = list(np.cumsum([len(z['pose']) for z in Zs]))[:-1]
    out = dict(cat=cat, k=len(case), found=len(pieces), cut_err=[], true_rank=[], shifted_agree=[],
               pre_right=0, pre_wrong=0, pre_none=0, shifted_pre=0, shifted_n=0, clip=case[0][0])
    if len(pieces) == len(case):
        cuts = [(pieces[i][1] + pieces[i + 1][0]) / 2 for i in range(len(pieces) - 1)]
        out['cut_err'] = [abs(a - b) for a, b in zip(cuts, bounds)]
        gl = T['glist'][cat]
        signer = T['clips'][case[0][0]]['signer']
        S = []
        for (s, e, _), (_, g) in zip(pieces, case):
            F = feats(Z, s, e + 1)
            sc = gloss_scores(F, signer) if F is not None else {}
            out['true_rank'].append(rank_of(sc, g))
            j = gl.index(g) + 1 if g in gl else -1
            if 0 < j < len(gl):
                out['shifted_agree'].append(rank_of(sc, gl[j]) <= AGREE_RANK)
            S.append(sc)
        truth = [g for _, g in case]
        pre, _ = preselect(S, truth, gl)
        for p_, g in zip(pre, truth):
            out['pre_none' if not p_ else 'pre_right' if p_ == g else 'pre_wrong'] += 1
        # the original mistake: the sequence is off by one. How many pieces would still be pre-selected (all wrong)?
        for off in (-1, 1):
            i0 = gl.index(truth[0]) + off
            if 0 <= i0 and i0 + len(truth) <= len(gl):
                pre, _ = preselect(S, gl[i0:i0 + len(truth)], gl)
                out['shifted_pre'] += sum(1 for p_ in pre if p_); out['shifted_n'] += len(pre)
    return out


def selftest_cases(cat, T, per_cat, rng):
    lab, gl = T['lab'], T['glist'][cat]
    take = collections.defaultdict(list)
    for x in lab.values():
        if x['cat'] == cat:
            take[x['signer']].append(x)
    cases = []
    for s, xs in take.items():
        xs.sort(key=lambda x: (x['name_gid'], x['clip']))
        ok = [x['decision'] in ('keep', 'v1_link') and x['final_gid'] == x['name_gid'] and not is_long(T['clips'][x['clip']], T['med'])
              and T['clips'][x['clip']]['status'] == 'use' for x in xs]
        for i in range(len(xs)):
            k = rng.randint(2, 5)
            w = xs[i:i + k]
            if len(w) == k and all(ok[i:i + k]) and all(gl.index(w[j + 1]['final_gid']) == gl.index(w[j]['final_gid']) + 1 for j in range(k - 1)):
                cases.append([(x['clip'], x['final_gid']) for x in w])
    rng.shuffle(cases)
    return cases[:per_cat]


def summarise(R):
    R = [r for r in R if r]
    cnt = np.mean([r['found'] == r['k'] for r in R]) if R else float('nan')
    ce = [e for r in R for e in r['cut_err']]
    tr = [x for r in R for x in r['true_rank']]
    sh = [x for r in R for x in r['shifted_agree']]
    return dict(cases=len(R), count_correct=round(float(cnt), 3),
                cut_err_median=float(np.median(ce)) if ce else None,
                cut_within_10f=round(float(np.mean([e <= 10 for e in ce])), 3) if ce else None,
                true_top1=round(float(np.mean([x == 1 for x in tr])), 3) if tr else None,
                true_top3=round(float(np.mean([x <= 3 for x in tr])), 3) if tr else None,
                one_piece_shifted_agrees=round(float(np.mean(sh)), 3) if sh else None,
                preselected_right=sum(r['pre_right'] for r in R), preselected_WRONG=sum(r['pre_wrong'] for r in R),
                left_to_reviewer=sum(r['pre_none'] for r in R),
                shifted_seq_pieces=sum(r['shifted_n'] for r in R), shifted_seq_preselected_WRONG=sum(r['shifted_pre'] for r in R),
                miscounted_more=sum(1 for r in R if r['found'] > r['k']), miscounted_fewer=sum(1 for r in R if r['found'] < r['k']))


# ---------------------------------------------------------------- main
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=5); ap.add_argument('--cats', default='')
    ap.add_argument('--clips', default=''); ap.add_argument('--selftest-only', action='store_true')
    ap.add_argument('--no-selftest', action='store_true'); ap.add_argument('--per-cat', type=int, default=30)
    a = ap.parse_args()
    clips, lab, ext, med, gname, glist = read_tables()
    T = dict(clips=clips, lab=lab, ext=ext, med=med, gname=gname, glist=glist)
    todo = [c for c, r in clips.items() if is_long(r, med)]
    if a.clips:
        todo = [c for c in a.clips.split(',')]
    if a.cats:
        todo = [c for c in todo if clips[c]['cat'] in a.cats.split(',')]
    cats = sorted(set(clips[c]['cat'] for c in todo) | (set() if a.no_selftest else set(glist)))
    if a.cats:
        cats = [c for c in cats if c in a.cats.split(',')]
    old = json.load(open(OUT)) if os.path.exists(OUT) else dict(clips={})
    # keep earlier results only if made by this version of the splitter from the same source video
    res = {c: r for c, r in old.get('clips', {}).items() if r.get('version') == VERSION and c in clips
           and os.path.exists(f'{LINK}/{c}.mp4') and r.get('sig') == source_sig(c)}
    old_done = set(res) if not a.clips else set()
    ST = collections.defaultdict(list)
    rng = random.Random(7)
    t0 = time.time()
    for cat in cats:
        X, Xm, meta = build_refs(cat, clips, lab, med)
        if not len(X):
            print(f'cat {cat}: no reference clips, skipped', flush=True)
            continue
        cl = [c for c in todo if clips[c]['cat'] == cat and c not in old_done] if not a.selftest_only else []
        cases = selftest_cases(cat, T, a.per_cat, rng) if not a.no_selftest else []
        with Pool(a.workers, initializer=init, initargs=(T, X, Xm, meta)) as p:
            for r in p.imap_unordered(propose, cl):
                res[r['clip']] = r
            for r in p.imap_unordered(selftest_case, cases):
                if r:
                    ST[cat].append(r)
        print(f'cat {cat}: {len(cl)} long clips, {len(cases)} self-test cases, {(time.time() - t0) / 60:.1f} min', flush=True)
    if not a.selftest_only:
        tmp = OUT + '.tmp'
        json.dump(dict(version=VERSION, created=time.strftime('%Y-%m-%d %H:%M:%S'),
                       params=dict(LONG_X=LONG_X, LONG_MIN=LONG_MIN, UP=UP, DOWN=DOWN, PAUSE_MIN=PAUSE_MIN, MIN_SIGN=MIN_SIGN,
                                   PAD=PAD, AGREE_RANK=AGREE_RANK), clips=res), open(tmp, 'w'), ensure_ascii=False)
        os.replace(tmp, OUT)
        P = [r for r in res.values()]
        print(f'{len(P)} clips -> {sum(len(r["pieces"]) for r in P)} pieces; blocked {sum(1 for r in P if r.get("blocked"))}; '
              f'count agrees with aligner {sum(1 for r in P if r["seq"] and len(r["seq"]) == len(r["pieces"]))}; '
              f'pieces pre-selected {sum(1 for r in P for x in r["pieces"] if x["preselect"])}')
    if ST:
        allr = [x for v in ST.values() for x in v]
        summ = dict(all=summarise(allr), by_cat={c: summarise(v) for c, v in sorted(ST.items())},
                    created=time.strftime('%Y-%m-%d %H:%M:%S'), per_cat=a.per_cat)
        json.dump(summ, open(SELF, 'w'), indent=1)
        print('self-test:', json.dumps(summ['all']))
