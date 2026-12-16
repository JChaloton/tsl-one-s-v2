"""Rank the shifted runs found by scan.py, so they can be checked by eye in priority order.

usage: summarise_runs.py MATCH.csv SCAN_FLAGS.csv OUT_runs.csv
A 'run' = consecutive clips of one signer x category whose best match sits the same number of glosses away
in the category order (scan.py's run tag). Priority: long runs, many strong mismatches, in categories
where the matcher is reliable (category top-1 accuracy).
"""
import csv, sys, collections, os
match, flags, out = sys.argv[1:4]
H = os.path.expanduser('~/tsl-one-s-v2')
catname = {f'{int(l.split("_", 1)[0]):02d}': l.strip().split('_', 1)[1] for l in open(f'{H}/pipeline/categories.txt')}
M = list(csv.DictReader(open(match)))
acc = collections.defaultdict(list)
for r in M:
    acc[r['cat']].append(r['rank'] == '1')
acc = {c: sum(v) / len(v) for c, v in acc.items()}
F = list(csv.DictReader(open(flags)))
groups = collections.defaultdict(list)
for f in F:
    if f['run']:
        groups[(f['signer'], f['cat'], f['run'])].append(f)
# split groups with the same tag into contiguous blocks (scan tags each block with its own length/offset)
runs = []
for (s, c, tag), fs in groups.items():
    fs.sort(key=lambda f: f['video'])
    n = int(tag.split(':')[0][3:]); off = int(tag.split('off')[1])
    for i in range(0, len(fs), n):
        b = fs[i:i + n]
        strong = sum(int(f['strong']) for f in b)
        ratio = sum(float(f['ratio']) for f in b) / len(b)
        score = len(b) * (0.5 + strong / len(b)) * acc[c] * ratio
        runs.append(dict(signer=s, cat=c, category=catname.get(c, ''), first=b[0]['video'], last=b[-1]['video'],
                         n=len(b), offset=off, strong=strong, mean_ratio=round(ratio, 2), cat_top1=round(acc[c], 2),
                         score=round(score, 2),
                         clips=' '.join(f['video'] for f in b)))
runs.sort(key=lambda r: -r['score'])
with open(out, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(runs[0])); w.writeheader(); w.writerows(runs)
tiers = collections.Counter('A' if r['n'] >= 4 and r['strong'] >= 2 else 'B' if r['n'] >= 3 else 'C' for r in runs)
print(f'{len(runs)} runs; tier A (>=4 clips, >=2 strong): {tiers["A"]}, B (3 clips): {tiers["B"]}, C (2 clips): {tiers["C"]}')
print('clips in runs:', sum(r['n'] for r in runs), '| isolated strong mismatches:', sum(1 for f in F if not f['run'] and f['strong'] == '1'))
print('\nTop 25 runs:')
for r in runs[:25]:
    print(f"  {r['first']}..{r['last'][-4:]}  n={r['n']:2d} off={r['offset']:+d} strong={r['strong']:2d} ratio={r['mean_ratio']:.2f} "
          f"{r['category'][:18]:18s} (cat top1 {r['cat_top1']:.2f})")
print('\nCategories where the matcher is weak (top-1 < 0.4): ' + ', '.join(f'{c} {catname.get(c, "")} {a:.2f}' for c, a in sorted(acc.items()) if a < 0.4))
