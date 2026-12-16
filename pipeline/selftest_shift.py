"""Known-answer self-test for align_v2: can it undo a large positional shift?

Takes a clean take (every clip kept its file-name label in audit_v2/full/align.csv, no retakes, >= MINLEN
clips), pretends the signer skipped K consecutive glosses at position M and the clips were numbered by
position (a positional shift): the K clips are dropped and every later clip is renamed K glosses too low.
Then runs align_category on that category and checks every renamed clip:
  fixed   proposed gloss == true gloss
  auto    fixed AND finalize_v2 would apply it without review (margin >= 0.5 and run >= 3)
  wrong   proposed something else (would reach review if margin < 0.5 or run < 3, else a silent error)
usage: selftest_shift.py [--cats 17,19,30] [--k 1,3,5,8,12] [--takes 2] [--where mid,late]
"""
import argparse, csv, os, sys, collections, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from align_v2 import align_category

H = os.path.expanduser('~/tsl-one-s-v2')
P = dict(skip=0.2, repeat=0.25, junk=0.35)     # as in pipeline/README.md
PRIOR, ROUNDS, AUTO, MIN_RUN, MINLEN = 0.1, 3, 0.5, 3, 25

ap = argparse.ArgumentParser()
ap.add_argument('--cats', default='17,19,30'); ap.add_argument('--k', default='1,3,5,8,12')
ap.add_argument('--takes', type=int, default=2); ap.add_argument('--where', default='mid,late')
a = ap.parse_args()

A = list(csv.DictReader(open(f'{H}/audit_v2/full/align.csv')))
bytake = collections.defaultdict(list)
for r in A:
    bytake[(r['cat'], r['signer'])].append(r)
clean = collections.defaultdict(list)
for (c, s), rs in bytake.items():
    if len(rs) >= MINLEN and all(r['changed'] == '0' and not r['retake_of'] and not r['retaken_by'] for r in rs) \
            and len({r['name_gid'] for r in rs}) == len(rs):
        clean[c].append(s)

summary = []
for cat in a.cats.split(','):
    src = f'{H}/audit_v2/pairwise/cat_{cat}.npz'
    z = dict(np.load(src))
    glosses = sorted(set(z['gid'])); gpos = {g: i for i, g in enumerate(glosses)}
    for s in sorted(clean[cat])[:a.takes]:
        idx = sorted(np.where(z['signer'] == s)[0], key=lambda i: z['gid'][i])
        for where in a.where.split(','):
            for K in map(int, a.k.split(',')):
                M = len(idx) // 3 if where == 'mid' else len(idx) - K - 6     # 'late': only ~6 renamed clips
                if M < 2 or M + K >= len(idx) - 2:
                    continue
                drop = set(idx[M:M + K]); keep = [i for i in range(len(z['gid'])) if i not in drop]
                zz = {k: v[keep] if v.ndim == 1 else v[np.ix_(keep, keep)] for k, v in z.items()}
                truth = {}
                for j in idx[M + K:]:
                    ni = keep.index(j); t = z['gid'][j]
                    truth[str(zz['clips'][ni])] = t
                    zz['gid'][ni] = glosses[gpos[t] - K]                  # numbered by position
                    zz['gloss'][ni] = '?'
                with tempfile.TemporaryDirectory() as d:
                    f = os.path.join(d, f'cat_{cat}.npz'); np.savez(f, **zz)
                    rows = align_category(f, P, ROUNDS, PRIOR)
                rr = [r for r in rows if r['clip'] in truth]
                # run of equal offsets, as finalize_v2 counts it
                take = sorted((r for r in rows if r['signer'] == s), key=lambda r: (r['name_gid'], r['clip']))
                off = [None if r['proposed_gid'] == 'junk' else gpos[r['proposed_gid']] - gpos[r['name_gid']] for r in take]
                run = {}
                i = 0
                while i < len(take):
                    j = i
                    while j + 1 < len(take) and off[j + 1] == off[i]:
                        j += 1
                    for r in take[i:j + 1]:
                        run[r['clip']] = j - i + 1
                    i = j + 1
                fixed = [r for r in rr if r['proposed_gid'] == truth[r['clip']]]
                auto = [r for r in fixed if float(r['margin']) >= AUTO and run[r['clip']] >= MIN_RUN]
                wrong = [r for r in rr if r['proposed_gid'] != truth[r['clip']]]
                silent = [r for r in wrong if r['changed'] == '1' and float(r['margin']) >= AUTO and run[r['clip']] >= MIN_RUN]
                untouched = [r for r in rr if r['changed'] == '0']
                before = [r for r in take if r['clip'] not in truth and r['changed'] == '1']
                line = dict(cat=cat, signer=s, where=where, K=K, renamed=len(rr), fixed=len(fixed), auto=len(auto),
                            wrong=len(wrong), left_as_named=len(untouched), silent_wrong=len(silent),
                            broke_clean_clips=len(before))
                summary.append(line)
                print(line, flush=True)
out = f'{H}/work/selftest_shift.csv'
with open(out, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
print('->', out)
