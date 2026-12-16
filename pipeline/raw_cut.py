"""Propose one cut per announced word in the original recordings.

usage: raw_cut.py SCHOOL CAT_FOLDER [...] OUT.csv
Inputs: work/raw_match/<school>/<cat>.csv (announced words matched to glosses), pose_raw/<school>/*/<file>.npz.
For each matched word i of a file, the sign is searched between the end of word i and the start of the next
matched word (or the end of the file). Activity = the higher wrist above its resting height (resting height = the
file's 90th percentile of wrist height, in shoulder widths). Active frames closer than GAP are joined; the longest
active run in the window is the sign, padded by PAD frames.
Output: school, cat, file, gid, gloss, word, word_start, win_start, win_end, sign_start, sign_end (seconds),
        start_f, end_f, n_runs (active runs in the window; >1 = check for repeats / false starts), kind, flag,
        retake, replaced_by
Retakes (see retake_lib.py): when the signer made the wrong sign, that one sign was recorded again as a separate
short file (camera name only, e.g. IMG_0094). A file in which exactly one gloss was announced is a retake file:
  retake='retake'        the cut in the retake file; it carries the gloss
  retake='first take'    the cut of the same gloss in the nearest earlier file of the same camera: the wrong sign,
                         replaced_by = the retake file; it is not used
A retake file with no earlier take of its gloss in the same camera is flagged (a skipped gloss recorded afterwards,
or a misheard word) and not tied to anything. Pilot check: the five retake files IMG_0086-0090 are paired with
IMG_0085, and IMG_0094 (0933) with IMG_0093, as the hand-cut clips show (retakes.py finds the same pairs).
"""
import csv, glob, os, sys, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from retake_lib import single_word_files, first_take_file

H = os.path.expanduser('~/tsl-one-s-v2')
UP, GAP, PAD, MIN_LEN = 0.35, 8, 3, 8


def activity(npz):
    z = np.load(npz)
    P = z['pose'][:, :, :2].astype(np.float32)
    s = np.linalg.norm((P[:, 11] - P[:, 12]) * [float(z['width']) / float(z['height']), 1], axis=1) + 1e-6
    sh = (P[:, 11, 1] + P[:, 12, 1]) / 2
    y = (np.fmin(P[:, 15, 1], P[:, 16, 1]) - sh) / s          # higher wrist, in shoulder widths below the shoulders
    rest = np.nanpercentile(y, 90) if np.isfinite(y).any() else 0
    a = (rest - y) > UP
    a[np.isnan(y)] = False
    return a, float(z['fps']) or 30.0, len(P)


def runs(a, lo, hi):
    """active runs in frames [lo, hi), joining gaps shorter than GAP."""
    idx = np.where(a[lo:hi])[0] + lo
    if not len(idx):
        return []
    out = [[idx[0], idx[0]]]
    for i in idx[1:]:
        if i - out[-1][1] <= GAP:
            out[-1][1] = i
        else:
            out.append([i, i])
    return [r for r in out if r[1] - r[0] + 1 >= MIN_LEN]


if __name__ == '__main__':
    school, cats, out = sys.argv[1], sys.argv[2:-1], sys.argv[-1]
    pose = {}
    for f in glob.glob(f'{H}/pose_raw/{school}/*/*.npz'):
        pose[os.path.basename(str(np.load(f)['src']))] = f
    rows = []
    for cat in cats:
        M = [r for r in csv.DictReader(open(f'{H}/work/raw_match/{school}/{cat}.csv')) if r['kind'] in ('word', 'uncertain') or (r['kind'] == 'unheard' and r['gid'])]
        byf = collections.defaultdict(list)
        for r in M:
            byf[r['file']].append(r)
        for f, ws in byf.items():
            if f not in pose:
                continue
            a, fps, n = activity(pose[f])
            # several words in one speech segment (a word heard in parts): one cut per segment
            seen, ws2 = set(), []
            for w in sorted(ws, key=lambda w: (float(w['start']), w['kind'] != 'word')):
                if w['start'] not in seen:
                    seen.add(w['start']); ws2.append(w)
            ws = ws2
            for i, w in enumerate(ws):
                lo = int(float(w['end']) * fps)                     # the sign follows the spoken word
                hi = int(float(ws[i + 1]['start']) * fps) if i + 1 < len(ws) else n
                rs = runs(a, lo, min(hi, n))
                d = dict(school=school, cat=cat, file=f, gid=w['gid'], gloss=w['gloss_en'], word=w['text'],
                         word_start=float(w['start']), win_start=round(lo / fps, 2), win_end=round(min(hi, n) / fps, 2),
                         kind=w['kind'], n_runs=len(rs))
                if rs:
                    r = max(rs, key=lambda r: r[1] - r[0])
                    s0, s1 = max(r[0] - PAD, lo), min(r[1] + PAD, n - 1)
                    d.update(start_f=s0, end_f=s1, sign_start=round(s0 / fps, 2), sign_end=round(s1 / fps, 2),
                             flag='several movements' if len(rs) > 1 else '')
                else:
                    d.update(start_f='', end_f='', sign_start='', sign_end='', flag='no sign found')
                d.update(retake='', replaced_by='')
                rows.append(d)
        # retakes: one announced gloss in a file -> it replaces the same gloss in an earlier file of the same camera
        gids = collections.defaultdict(set)
        for r in M:
            gids[r['file']].add(r['gid'])
        crow = [d for d in rows if d['cat'] == cat]
        for f, g in single_word_files(M).items():
            bf = first_take_file(f, g, gids)
            for d in crow:
                if d['file'] == f:
                    d['retake'] = 'retake'
                    if not bf:
                        d['flag'] = '; '.join(x for x in (d['flag'], f'retake file: no earlier take of {g} by this camera '
                                                          '(a skipped gloss recorded afterwards, or a misheard word?)') if x)
                elif bf and d['file'] == bf and d['gid'] == g:
                    d['retake'] = 'first take'; d['replaced_by'] = f
                    d['flag'] = '; '.join(x for x in (d['flag'], f'wrong sign: replaced by retake {f}') if x)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    c = collections.Counter(r['flag'] or 'ok' for r in rows)
    print(f'{len(rows)} proposed cuts: {dict(c)}')
    print('retake files:', sum(r['retake'] == 'retake' for r in rows), '; first takes replaced:',
          sum(r['retake'] == 'first take' for r in rows))
    for r in rows:
        if r['retake']:
            print(f"  {r['retake']:10s} {r['file']} {r['gid']} {r['gloss']} {r['replaced_by']}")
