"""Compare automatic cuts (raw_cut.py) with the hand-cut clips located in the originals (raw_locate.py).

usage: pilot_eval.py CUTS.csv LOCATE.csv OUT.csv
Each automatic cut is paired with the hand-cut clip it overlaps most in the same original. Reports overlap (IoU),
start/end differences in frames, and whether the spoken word agrees with the hand-cut clip's current label.
"""
import csv, collections, sys
import numpy as np

C = list(csv.DictReader(open(sys.argv[1]))); L = list(csv.DictReader(open(sys.argv[2])))
byf = collections.defaultdict(list)
for l in L:
    byf[l['raw_file']].append(l)
out, used = [], set()
for c in C:
    d = dict(file=c['file'], word=c['word'], gid=c['gid'], gloss=c['gloss'], kind=c['kind'], flag=c['flag'],
             sign_start=c['sign_start'], sign_end=c['sign_end'], clip='', clip_label='', clip_decision='', iou='', d_start='', d_end='', result='')
    if not c['start_f']:
        d['result'] = 'no sign found'; out.append(d); continue
    s, e = int(c['start_f']), int(c['end_f'])
    best, bo = None, 0
    for l in byf.get(c['file'], []):
        o = min(e, int(l['end_f'])) - max(s, int(l['start_f']))
        if o > bo:
            bo, best = o, l
    if best is None:
        d['result'] = 'no hand-cut clip here'; out.append(d); continue
    used.add(best['clip'])
    iou = bo / (max(e, int(best['end_f'])) - min(s, int(best['start_f'])))
    d.update(clip=best['clip'], clip_label=best['label'], clip_decision=best['decision'], iou=round(iou, 2),
             d_start=s - int(best['start_f']), d_end=e - int(best['end_f']),
             result='same label' if c['gid'] == best['label'] else 'different label')
    out.append(d)
with open(sys.argv[3], 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
ok = [d for d in out if d['iou'] != '']
iou = np.array([d['iou'] for d in ok]); ds = np.array([d['d_start'] for d in ok]); de = np.array([d['d_end'] for d in ok])
print(f"{len(C)} automatic cuts: {dict(collections.Counter(d['result'] for d in out))}")
print(f"boundaries vs hand cut: IoU median {np.median(iou):.2f}, IoU >= 0.7 in {(iou >= 0.7).sum()}/{len(iou)}; "
      f"start within 10 frames {(abs(ds) <= 10).sum()}, end within 10 frames {(abs(de) <= 10).sum()}")
missed = [l['clip'] for l in L if l['clip'] not in used]
print(f"hand-cut clips without an automatic cut: {len(missed)} of {len(L)}: {missed}")
