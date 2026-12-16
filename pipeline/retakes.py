"""Find retakes among the V2 clips -> work/v2_retakes.csv

usage: retakes.py [OUT.csv]
A retake is a sign recorded again as a single clip because the first take was the wrong sign (see retake_lib.py).
Two independent ways to find one:
  suffix  the clip is named SS_CC_GGGG_n and the first take SS_CC_GGGG exists (the author has looked at it)
  raw     the clip was located (raw_locate.py) in an original with one announced word, and the first take is the
          clip of the same signer located in an earlier file of the same camera at the same announced word
Columns: clip, signer, cat, name_gid, base (first take, '' if it was not cut or was deleted), n (order within the
group), latest (1 = the last retake: the one used), how (suffix / raw / suffix+raw), raw_file, raw_gid,
base_raw_file, check, note
  check  ''           consistent
         no_base      no first take among the clips: the clip is not tied to anything (it is the only clip of
                      its slot); listed for information
         conflict     the file name and the originals give different first takes -> review
Safeguard: a raw location is used only when it is clear (distance <= 0.6 x the second best).
"""
import csv, glob, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from retake_lib import suffix_retake, camera, matched, single_word_files, first_take_file

H = os.path.expanduser('~/tsl-one-s-v2')
out = sys.argv[1] if len(sys.argv) > 1 else f'{H}/work/v2_retakes.csv'
clips = {r['clip']: r for r in csv.DictReader(open(f'{H}/work/v2_clips.csv')) if r['status'] != 'dup'}

R = {}                                       # clip -> row
for c, r in clips.items():
    s = suffix_retake(c)
    if not s:
        continue
    base, n = s
    R[c] = dict(clip=c, signer=r['signer'], cat=r['cat'], name_gid=r['gid'], base=base if base in clips else '', n=n,
                latest=0, how='suffix', raw_file='', raw_gid='', base_raw_file='',
                check='' if base in clips else 'no_base',
                note='' if base in clips else f'{base} is not among the clips (first take deleted?)')

# raw evidence: announced words per original, and where each clip sits in the originals
words = {}                                   # (cat, file) -> [(start, gid)]
single = {}                                  # (cat, file) -> gid
for f in glob.glob(f'{H}/work/raw_match/*/*.csv'):
    cat = os.path.basename(f).split('_')[0].zfill(2)
    rows = list(csv.DictReader(open(f)))
    for r in matched(rows):
        words.setdefault((cat, r['file']), []).append((float(r['start']), r['gid']))
    for fn, g in single_word_files(rows).items():
        single[(cat, fn)] = g
loc = {}
for f in glob.glob(f'{H}/work/pilot/locate.csv') + glob.glob(f'{H}/work/raw_locate/*.csv'):
    for r in csv.DictReader(open(f)):
        if r['dist'] and r['second_dist'] and float(r['dist']) <= 0.6 * float(r['second_dist']):
            loc[r['clip']] = r


def announced(cat, fn, t):
    """gid of the last word announced before time t in an original."""
    w = [g for s, g in sorted(words.get((cat, fn), [])) if s <= t + 0.5]
    return w[-1] if w else ''


at = collections.defaultdict(list)           # (signer, cat, file, gid) -> clips located there at that word
for c, r in loc.items():
    at[(r['signer'], r['cat'], r['raw_file'], announced(r['cat'], r['raw_file'], float(r['start_s'])))].append(c)
for c, r in loc.items():
    key = (r['cat'], r['raw_file'])
    if key not in single or c not in clips:
        continue
    g = single[key]
    bygf = collections.defaultdict(set)
    for (cat, fn), ws in words.items():
        if cat == r['cat']:
            bygf[fn] = {x for _, x in ws}
    bf = first_take_file(r['raw_file'], g, bygf)
    cand = [b for b in at.get((r['signer'], r['cat'], bf, g), []) if b != c] if bf else []
    base = cand[0] if len(cand) == 1 else ''
    note = ('' if base else f'no clip of signer {r["signer"]} at the first take of {g} in {bf}' if bf
            else f'no earlier file of this camera announces {g} (a skipped gloss recorded afterwards?)')
    if len(cand) > 1:
        note = f'several clips at the first take: {" ".join(cand)}'
    if c in R:
        e = R[c]
        e.update(how='suffix+raw', raw_file=r['raw_file'], raw_gid=g, base_raw_file=bf or '')
        if base and e['base'] and base != e['base']:
            e.update(check='conflict', note=f'file name says {e["base"]}, original says {base}')
        elif base and not e['base']:
            e.update(base=base, check='', note=f'first take found in the original ({bf})')
    else:
        R[c] = dict(clip=c, signer=r['signer'], cat=r['cat'], name_gid=clips[c]['gid'], base=base, n=0, latest=0,
                    how='raw', raw_file=r['raw_file'], raw_gid=g, base_raw_file=bf or '',
                    check='' if base else 'no_base', note=note)

# order within a group; the last retake is the one used
grp = collections.defaultdict(list)
for e in R.values():
    if e['base']:
        grp[e['base']].append(e)
for b, es in grp.items():
    es.sort(key=lambda e: (e['n'] or 999, camera(e['raw_file'])[1] if e['raw_file'] and camera(e['raw_file']) else 0, e['clip']))
    for i, e in enumerate(es, 1):
        e['n'] = i; e['latest'] = int(i == len(es))
    if b in R:                                   # a first take that is itself a retake: chains are not expected
        for e in es:
            e.update(check='conflict', note=(e['note'] + '; ' if e['note'] else '') + f'{b} is itself a retake')
rows = sorted(R.values(), key=lambda e: e['clip'])
with open(out, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(out, len(rows), 'retake clips;', dict(collections.Counter((e['how'], e['check'] or 'ok') for e in rows)))
print('groups (first take + retakes):', len(grp), '; groups with more than one retake:', sum(len(v) > 1 for v in grp.values()))
for e in rows:
    if e['how'] != 'suffix' or e['check'] == 'conflict':
        print(' ', e['clip'], e['how'], 'base', e['base'] or '-', e['raw_file'], e['raw_gid'], e['check'], e['note'])
