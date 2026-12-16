"""Per signer x category: how much of the take is consistently shifted, and by how many glosses.
For each clip, offset = position(best-matching gloss) - position(labelled gloss) in the category's gloss order.
A take whose clips share one nonzero offset far more often than chance has a block-numbering problem.
usage: take_offsets.py MATCH.csv OUT.csv"""
import csv, sys, collections, os
H = os.path.expanduser('~/tsl-one-s-v2')
catname = {f'{int(l.split("_", 1)[0]):02d}': l.strip().split('_', 1)[1] for l in open(f'{H}/pipeline/categories.txt')}
M = list(csv.DictReader(open(sys.argv[1])))
order = collections.defaultdict(set)
for r in M: order[r['cat']].add(r['label'])
pos = {(c, g): i for c, gs in order.items() for i, g in enumerate(sorted(gs))}
acc = collections.defaultdict(list)
for r in M: acc[r['cat']].append(r['rank'] == '1')
acc = {c: sum(v) / len(v) for c, v in acc.items()}
by = collections.defaultdict(list)
for r in M: by[(r['signer'], r['cat'])].append(r)
out = []
for (s, c), rs in by.items():
    offs = [pos[(c, r['pred'])] - pos[(c, r['label'])] for r in rs]
    cnt = collections.Counter(o for o in offs if o != 0)
    k, nk = cnt.most_common(1)[0] if cnt else (0, 0)
    n0 = offs.count(0)
    # expected share of any single nonzero offset if errors were random ~ 2/len(glosses)
    out.append(dict(signer=s, cat=c, category=catname[c], clips=len(rs), cat_top1=round(acc[c], 2),
                    top1_this_take=round(n0 / len(rs), 2), main_offset=k, n_main_offset=nk,
                    share_main_offset=round(nk / len(rs), 2),
                    excess=round(nk / len(rs) - (1 - acc[c]) * 2 / max(len(order[c]), 2), 2)))
out.sort(key=lambda r: -r['excess'])
with open(sys.argv[2], 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
flag = [r for r in out if r['n_main_offset'] >= 4 and r['share_main_offset'] >= 0.25]
print(f'{len(out)} takes; {len(flag)} with >=4 clips and >=25% sharing one nonzero offset')
for r in flag[:60]:
    print(f"  s{r['signer']} c{r['cat']} {r['category'][:16]:16s} clips={r['clips']:3d} take_top1={r['top1_this_take']:.2f} "
          f"(cat {r['cat_top1']:.2f})  offset {r['main_offset']:+d} on {r['n_main_offset']} clips ({r['share_main_offset']:.0%})")
