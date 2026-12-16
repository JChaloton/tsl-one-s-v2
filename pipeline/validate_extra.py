"""Score label_extra.py proposals against the V1 answer key (extra clips confidently linked to a V1 release
clip, label updates applied; rejected/review clips left out).

usage: validate_extra.py EXTRA_LABELS.csv [--auto .5]
"""
import csv, sys, collections
import numpy as np

AUTO = float(sys.argv[sys.argv.index('--auto') + 1]) if '--auto' in sys.argv else 0.5
R = [r for r in csv.DictReader(open(sys.argv[1])) if r['decision'] == 'v1_link']
print(f'answer key: {len(R)} linked extra clips')
by = collections.defaultdict(list)
for r in R:
    by[r['kind']].append(r)
for kind, rs in sorted(by.items()):
    ok = [r['proposed_gid'] == r['final_gid'] for r in rs]
    t1 = [r['top1_gid'] == r['final_gid'] for r in rs]
    print(f'  {kind}: {len(rs)} clips, proposal correct {sum(ok)} ({np.mean(ok):.0%}), plain top-1 {np.mean(t1):.0%}')
    if kind in ('segment', 'placeholder'):
        for th in (0.2, 0.3, 0.5, 0.8):
            sel = [r for r in rs if r['proposed_gid'] not in ('', 'junk') and float(r['margin'] or 0) >= th]
            if sel:
                print(f'     margin >= {th}: {len(sel)} clips, correct {sum(r["proposed_gid"] == r["final_gid"] for r in sel)}')
    bad = [r for r in rs if r['proposed_gid'] != r['final_gid']]
    for r in bad[:12]:
        print(f"     wrong: {r['clip']} -> {r['proposed_gid']} (margin {r['margin']}), V1 {r['final_gid']} via {r['v1_release_clip']}")
