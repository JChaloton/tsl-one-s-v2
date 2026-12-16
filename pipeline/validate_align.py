"""Score align_v2 output against the V1 answer key.

Truth for a Desktop clip = the published (V1) label of the release clip it is linked to (work/release_link.csv,
confident links only), with the label updates applied. Rejected/review clips are left out.
Reports: accuracy where the Desktop name is wrong (does the aligner fix it?) and where it is right
(does the aligner leave it alone?)."""
import csv, sys, os, collections
H = os.path.expanduser('~/tsl-one-s-v2')
A = {r['clip']: r for r in csv.DictReader(open(sys.argv[1]))}
corr = {r['v1_clip']: r for r in csv.DictReader(open(f'{H}/release/label_updates.csv'))}
truth = {}
for r in csv.DictReader(open(f'{H}/work/release_link.csv')):
    if not r['dist'] or float(r['dist']) > 1.0 or float(r['dist']) > 0.6 * float(r['second_best_dist']):
        continue
    c = corr.get(r['release_clip'])
    if c and c['action'] in ('reject', 'review'):
        continue
    g = c['new_gloss_id'] if c and c['action'] == 'relabel' else r['release_clip'].split('_')[2]
    truth[r['desktop_clip']] = g
for c in A:
    if c.startswith('15_23_'):
        truth[c] = f'{int(c[6:10]) + 1:04d}'
st = collections.Counter(); bad = collections.defaultdict(list)
for c, t in truth.items():
    if c not in A:
        continue
    r = A[c]; namewrong = r['name_gid'] != t; ok = r['proposed_gid'] == t
    key = ('name_wrong' if namewrong else 'name_right', 'ok' if ok else 'bad')
    st[key] += 1
    if not ok:
        bad[key[0]].append(f"{c}:{t}->{r['proposed_gid']}({r['margin']})")
nw = st[('name_wrong', 'ok')] + st[('name_wrong', 'bad')]; nr = st[('name_right', 'ok')] + st[('name_right', 'bad')]
print(f"answer key: {nw + nr} clips ({nw} with a wrong Desktop name)")
print(f"  wrong names fixed: {st[('name_wrong', 'ok')]}/{nw} ({st[('name_wrong', 'ok')] / max(nw, 1):.1%})")
print(f"  right names wrongly changed: {st[('name_right', 'bad')]}/{nr} ({st[('name_right', 'bad')] / max(nr, 1):.1%})")
if len(sys.argv) > 2:
    for k, v in bad.items():
        print(k, len(v), ' '.join(v[:40]))
