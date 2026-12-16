"""Contact sheets for checking label_extra.py proposals by eye.
Each group of 3 rows: the extra clip | another signer's closest clip of the PROPOSED gloss |
another signer's closest clip of the clip's plain best-matching gloss (top-1), or of the next gloss in the
category if top-1 equals the proposal.
usage: spotcheck_extra.py EXTRA_LABELS.csv CAT N SEED OUTPREFIX [MIN_MARGIN MAX_MARGIN] [kind]"""
import csv, sys, random, subprocess, os
import numpy as np
H = os.path.expanduser('~/tsl-one-s-v2')
lab, cat, n, seed, pre = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
lo = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0
hi = float(sys.argv[7]) if len(sys.argv) > 7 else 99.0
kind = sys.argv[8] if len(sys.argv) > 8 else 'segment'
rows = [r for r in csv.DictReader(open(lab)) if r['cat'] == cat and r['kind'] == kind and r['proposed_gid'] not in ('', 'junk')
        and lo <= float(r['margin']) < hi]
random.Random(seed).shuffle(rows); rows = rows[:n]
z = np.load(f'{H}/audit_v2/extra_dist/cat_{cat}.npz'); xc = list(z['xclips']); rc = list(z['rclips'])
L = {r['clip']: r for r in csv.DictReader(open(f'{H}/work/v2_labels.csv'))}
rg = np.array([L[c]['final_gid'] if L[c]['decision'] in ('keep', 'v1_link', 'auto', 'reviewed') else '' for c in rc])
rs = np.array([L[c]['signer'] for c in rc])
glosses = sorted({L[c]['name_gid'] for c in rc}); gname = {L[c]['name_gid']: L[c]['name_gloss'] for c in rc}
ix = {c: i for i, c in enumerate(xc)}


def ref(i, g, s):
    m = np.where((rg == g) & (rs != s))[0]
    return rc[m[np.argmin(z['Dr'][i, m])]] if len(m) else None


lines = []
for k in range(0, len(rows), 4):
    grp = []
    for r in rows[k:k + 4]:
        i = ix[r['clip']]; p = r['proposed_gid']
        alt = r['top1_gid'] if r['top1_gid'] != p else glosses[min(glosses.index(p) + 1, len(glosses) - 1)]
        a, b = ref(i, p, r['signer']), ref(i, alt, r['signer'])
        grp += [r['clip'], a or r['clip'], b or r['clip']]
        lines.append(f"{r['clip']}: proposed {p} {gname.get(p, '')} (margin {r['margin']}) | alt {alt} {gname.get(alt, '')}; refs {a}, {b}")
    out = f'{pre}_{k // 4}.jpg'
    subprocess.run(['bash', f'{H}/pipeline/sheet.sh', out] + grp, env=dict(os.environ, TSLG=f'{H}/work/linkdir_all'),
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print('\n'.join(lines))
