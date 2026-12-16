"""Contact sheets for checking proposed label changes by eye.
Each group of 3 rows: the clip | another signer's closest clip of the PROPOSED gloss | another signer's
closest clip of the FILE-NAME gloss. usage: spotcheck.py LABELS.csv CAT N SEED OUTPREFIX [decision]"""
import csv, sys, random, subprocess, os
import numpy as np
H = os.path.expanduser('~/tsl-one-s-v2')
lab, cat, n, seed, pre = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
dec = sys.argv[6] if len(sys.argv) > 6 else 'auto'
rows = [r for r in csv.DictReader(open(lab)) if r['cat'] == cat and r['decision'] == dec]
random.Random(seed).shuffle(rows); rows = rows[:n]
z = np.load(f'{H}/audit_v2/pairwise/cat_{cat}.npz'); clips = list(z['clips']); sg = np.array(z['signer']); gid = np.array(z['gid'])
ix = {c: i for i, c in enumerate(clips)}
def ref(i, g):
    m = np.where((gid == g) & (sg != sg[i]))[0]
    return clips[m[np.argmin(z['D'][i, m])]] if len(m) else None
lines = []
for k in range(0, len(rows), 4):
    grp = []
    for r in rows[k:k + 4]:
        i = ix[r['clip']]
        grp += [r['clip'], ref(i, r['proposed_gid']) or r['clip'], ref(i, r['name_gid']) or r['clip']]
        lines.append(f"{r['clip']}: name {r['name_gid']} {r['name_gloss']} -> proposed {r['proposed_gid']} {r['proposed_gloss']} (margin {r['margin']}); refs {grp[-2]}, {grp[-1]}")
    out = f'{pre}_{k // 4}.jpg'
    subprocess.run(['bash', f'{H}/pipeline/sheet.sh', out] + grp, env=dict(os.environ, TSLG=f'{H}/work/linkdir'),
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print('\n'.join(lines))
