"""Step 5: one proposed cut per announcement in every original (rid-keyed), with every cut check.

usage: raw_slots.py SCHOOL
Inputs: work/raw/words/<school>.csv, pose_orig/<rid>.npz(+.json), the ledger, work/v2_clips.csv (category median length).
Every voice segment that carries a word (heard, uncertain or inferred) or that has no recognised word is an
announcement; its window runs from the end of the segment to the start of the next announcement (or the end of the
file). Activity = the higher wrist above its resting height (raw_cut.py). The longest movement in the window is the
proposed sign; other movements are kept as alternatives (false start, repeat, a second sign).
An announcement with no word and no movement after it is dropped (chatter); every other one is a slot.
Missed announcements (added 2026-12-07; Chonburi known-answer gate: 135 of 298 disagreements were "spoken word one
before the known label"): when the recogniser hears no voice at all for announcement N, the window of N-1 runs over
sign N too, and the longest movement is often sign N. So when the next announcement's gloss skips k glosses of the
sequence (gid jumps by 2..1+MAX_SKIP) and the window holds more than one movement, the window is split at its
min(k, movements-1) longest rests (each >= MIN_REST_S). The first part keeps the word (flag 'gloss skipped after this
word'); every later part is its own slot rid#seg+j, kind 'unheard', no gloss (never a positional guess), flag
'announcement not heard'. Both flags send the slot to review.

Output work/raw/slots/<school>.csv, one row per slot:
  slot (rid#segment), rid, cat, seg, word_start, word_end, text, gid, gloss_en, kind, sim, gid2, sim2, ambiguous,
  fps, win_start_f, win_end_f, start_f, end_f (inclusive), n_runs, alt_runs, flags, retake, replaced_by
  and work/raw/slots/<school>_orphans.csv: movements not inside any window (before the first announcement):
  a sign without an announcement, never labelled automatically.
Flags (any flag sends the slot to review):
  no sign found | several movements | runs into the next announcement | moving during the announcement |
  short (< 0.4x category median) | long (> 2.5x) | hands tracked in < 60% | tracker jump |
  person missing | frame count mismatch (pose vs header: frame numbers unsafe) | no pose
Retakes (retake_lib rules, made safer): a file with exactly one announced gloss is a retake only if that gloss was
announced in an EARLIER multi-word file of the same camera series in the same category; the slot there is its first
take. Retake and first take are never automatic (the verdict also requires the same signer for both files).
"""
import collections, csv, json, os, statistics, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import raw_common as rc
from raw_cut import UP, GAP, PAD, MIN_LEN
from retake_lib import camera
import recording_order

SHORT, LONG = 0.4, 2.5
MAX_SKIP, MIN_REST_S = 3, 1.0


def skipped(gid, nxt):
    """glosses skipped between this announcement and the next one (0 when not a plain forward jump)."""
    try:
        k = int(nxt) - int(gid) - 1
    except (TypeError, ValueError):
        return 0
    return k if 1 <= k <= MAX_SKIP else 0


def split_points(rs, k, fps):
    """frames where a window holding movements rs is cut into parts, at the k longest rests of >= MIN_REST_S."""
    rests = sorted(((rs[j + 1][0] - rs[j][1], (rs[j][1] + rs[j + 1][0] + 1) // 2) for j in range(len(rs) - 1)),
                   reverse=True)
    return sorted(m for gap, m in rests[:k] if gap >= MIN_REST_S * fps)


def activity(npz):
    z = np.load(npz)
    asp = float(z['width']) / float(z['height'])
    P = z['pose'][:, :, :2].astype(np.float32)
    s = np.linalg.norm((P[:, 11] - P[:, 12]) * [asp, 1], axis=1) + 1e-6
    sh = (P[:, 11, 1] + P[:, 12, 1]) / 2
    y = (np.fmin(P[:, 15, 1], P[:, 16, 1]) - sh) / s
    rest = np.nanpercentile(y, 90) if np.isfinite(y).any() else 0
    act = (rest - y) > UP
    act[np.isnan(y)] = False
    c = (P[:, 11] + P[:, 12]) / 2 * [asp, 1]
    jump = np.r_[False, np.linalg.norm(np.diff(c, axis=0), axis=1) / s[1:] > 0.6]
    hands = ~np.isnan(z['lh'][:, 0, 0].astype(np.float32)) | ~np.isnan(z['rh'][:, 0, 0].astype(np.float32))
    person = ~np.isnan(P[:, 11, 0])
    return act, jump, hands, person, float(z['fps']) or 30.0, len(P)


def runs(a, lo, hi):
    idx = np.where(a[lo:hi])[0] + lo
    if not len(idx):
        return []
    out = [[int(idx[0]), int(idx[0])]]
    for i in idx[1:]:
        if i - out[-1][1] <= GAP:
            out[-1][1] = int(i)
        else:
            out.append([int(i), int(i)])
    return [r for r in out if r[1] - r[0] + 1 >= MIN_LEN]


def medians():
    by = collections.defaultdict(list)
    for r in csv.DictReader(open(f'{rc.H}/work/v2_clips.csv')):
        if r['n_frames'] and r['status'] == 'use':
            by[r['cat']].append(int(r['n_frames']))
    return {c: statistics.median(v) for c, v in by.items()}


if __name__ == '__main__':
    school = sys.argv[1]
    L = rc.load_ledger()
    med = medians()
    W = list(csv.DictReader(open(f'{rc.W}/words/{school}.csv', encoding='utf-8')))
    byrid = collections.defaultdict(list)
    for w in W:
        byrid[w['rid']].append(w)
    slots, orphans = [], []
    for rid, ws in sorted(byrid.items()):
        rc.check_source(rid, L)
        p = rc.pose_path(rid)
        meta = json.load(open(p + '.json')) if os.path.exists(p + '.json') else None
        fresh = meta and str(meta['size']) == L[rid]['size'] and str(meta['mtime']) == L[rid]['mtime']
        # one announcement per voice segment: the best word of the segment (heard > uncertain > inferred > none)
        rank = {'word': 0, 'uncertain': 1, 'inferred': 2, 'unheard': 3, 'junk': 4}
        seg = collections.defaultdict(list)
        for w in ws:
            seg[(w['start'], w['end'])].append(w)
        ann = []
        for (s0, s1), g in seg.items():
            g.sort(key=lambda w: (rank[w['kind']], -float(w['sim'] or 0)))
            best = g[0]
            labelled = [w for w in g if w['gid'] and w['kind'] != 'junk']
            if len({w['gid'] for w in labelled}) > 1:
                best = dict(best); best['flags_extra'] = 'two glosses heard in one voice segment'
            ann.append(dict(best, text=' '.join(w['text'] for w in g if w['text']), _s=float(s0), _e=float(s1)))
        ann.sort(key=lambda w: w['_s'])
        if not fresh:
            for w in ann:
                if w['gid']:
                    slots.append(dict(slot=f"{rid}#{w['seg']}", rid=rid, cat=w['cat'], seg=w['seg'], word_start=w['_s'], word_end=w['_e'],
                                      text=w['text'], gid=w['gid'], gloss_en=w['gloss_en'], kind=w['kind'], sim=w['sim'],
                                      gid2=w['gid2'], sim2=w['sim2'], ambiguous=w['ambiguous'], fps='', win_start_f='',
                                      win_end_f='', start_f='', end_f='', n_runs='', alt_runs='', flags='no pose', retake='', replaced_by=''))
            continue
        act, jump, hands, person, fps, n = activity(p)
        frames_bad = not meta['frames_ok']
        first_lo = n
        def cut(d, rs, flags, w, lo, hi, more):
            """the longest movement of [lo, hi) is the sign; every cut check (w: the announcement, None if unheard)."""
            if not rs:
                d.update(start_f='', end_f='', alt_runs='[]')
                flags.append('no sign found')
                return
            r = max(rs, key=lambda r: r[1] - r[0])
            s0, s1 = max(r[0] - PAD, lo), min(r[1] + PAD, hi - 1, n - 1)
            d.update(start_f=s0, end_f=s1, alt_runs=json.dumps([x for x in rs if x != r]))
            if len(rs) > 1:
                flags.append('several movements')
            if r[1] >= hi - 2 and more:
                flags.append('runs into the next announcement')
            if w and (act[int(w['_s'] * fps):lo].mean() > 0.3 if lo > int(w['_s'] * fps) else False):
                flags.append('moving during the announcement')
            L_ = s1 - s0 + 1; m = med.get(d['cat'], 66)
            if L_ < SHORT * m:
                flags.append('short')
            if L_ > LONG * m:
                flags.append('long')
            if hands[s0:s1 + 1].mean() < 0.6:
                flags.append('hands tracked in < 60%')
            if jump[s0:s1 + 1].any():
                flags.append('tracker jump')
            if person[s0:s1 + 1].mean() < 0.9:
                flags.append('person missing')

        for i, w in enumerate(ann):
            lo = int(round(w['_e'] * fps))
            hi = min(int(round(ann[i + 1]['_s'] * fps)) if i + 1 < len(ann) else n, n)
            first_lo = min(first_lo, int(w['_s'] * fps))
            rs = runs(act, lo, hi) if hi > lo else []
            if not rs and not w['gid']:
                continue                                    # chatter with nothing after it
            nxt = ann[i + 1]['gid'] if i + 1 < len(ann) else ''
            # a skip is only meaningful where the glosses were announced in gloss-ID order (recording_order.py)
            k = skipped(w['gid'], nxt) if w['gid'] and len(rs) > 1 and recording_order.ordered(school, w['cat']) else 0
            bounds = [lo] + (split_points(rs, k, fps) if k else []) + [hi]
            for j in range(len(bounds) - 1):
                p0, p1 = bounds[j], bounds[j + 1]
                prs = [r for r in rs if p0 <= r[0] < p1]
                flags = []
                if j == 0:
                    d = dict(slot=f"{rid}#{w['seg']}", rid=rid, cat=w['cat'], seg=w['seg'], word_start=round(w['_s'], 2),
                             word_end=round(w['_e'], 2), text=w['text'], gid=w['gid'], gloss_en=w['gloss_en'],
                             kind=w['kind'], sim=w['sim'], gid2=w['gid2'], sim2=w['sim2'], ambiguous=w['ambiguous'])
                    if w.get('flags_extra'):
                        flags.append(w['flags_extra'])
                    if len(bounds) > 2:
                        flags.append(f'gloss skipped after this word (next heard {nxt}): window split')
                else:                                       # a sign after an announcement nobody heard
                    t = round(p0 / fps, 2)
                    d = dict(slot=f"{rid}#{w['seg']}+{j}", rid=rid, cat=w['cat'], seg=w['seg'], word_start=t, word_end=t,
                             text='', gid='', gloss_en='', kind='unheard', sim='', gid2='', sim2='', ambiguous='0')
                    flags.append(f"announcement not heard (between {w['gid']} and {nxt})")
                d.update(fps=fps, win_start_f=p0, win_end_f=p1, n_runs=len(prs), retake='', replaced_by='')
                if frames_bad:
                    flags.append('frame count mismatch')
                cut(d, prs, flags, w if j == 0 else None, p0, p1, more=i + 1 < len(ann) or j < len(bounds) - 2)
                d['flags'] = '; '.join(flags)
                slots.append(d)
        for r in runs(act, 0, min(first_lo, n)):
            orphans.append(dict(rid=rid, start_f=r[0], end_f=r[1], fps=fps, note='movement before the first announcement'))
        if not ann:
            for r in runs(act, 0, n):
                orphans.append(dict(rid=rid, start_f=r[0], end_f=r[1], fps=fps, note='file without announcements'))
    # retakes
    by_cat = collections.defaultdict(lambda: collections.defaultdict(set))
    for s in slots:
        if s['gid']:
            by_cat[s['cat']][s['rid']].add(s['gid'])
    for cat, gids in by_cat.items():
        for rid, g in gids.items():
            if len(g) != 1:
                continue
            g = next(iter(g)); cam = camera(rid.split('/')[-1])
            if not cam:
                continue
            best = None
            for r2, g2 in gids.items():
                c2 = camera(r2.split('/')[-1])
                if r2 == rid or not c2 or c2[0] != cam[0] or c2[1] >= cam[1] or len(g2) < 2 or g not in g2:
                    continue
                if best is None or c2[1] > camera(best.split('/')[-1])[1]:
                    best = r2
            if not best:
                continue
            for s in slots:
                if s['rid'] == rid and s['gid'] == g:
                    s['retake'] = 'retake'; s['replaced_by'] = ''
                elif s['rid'] == best and s['gid'] == g:
                    s['retake'] = 'first take'; s['replaced_by'] = rid
    rc.write_csv(f'{rc.W}/slots/{school}.csv', slots)
    rc.write_csv(f'{rc.W}/slots/{school}_orphans.csv', orphans, ['rid', 'start_f', 'end_f', 'fps', 'note'])
    fl = collections.Counter(f.split(' (')[0] for s in slots for f in s['flags'].split('; ') if f)
    rc.log(f'{school}: {len(slots)} slots ({sum(1 for s in slots if not s["flags"])} without flags), '
           f'{len(orphans)} movements without an announcement; flags: {dict(fl)}; '
           f'retakes {sum(s["retake"] == "retake" for s in slots)}')
