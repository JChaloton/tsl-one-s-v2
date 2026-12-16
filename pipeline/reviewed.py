"""The reviewer's decisions (review/decisions.csv + review/splits.csv), read once, checked, for every later step.

A decision you saved on the review page is the strongest label the pipeline has. This module turns it into:
  gid      a gloss ID (4 digits): the clip IS this sign            -> anchor in the aligner + reference clip
  junk     not a sign                                               -> anchor 'junk' (no slot), never a reference
  multi    several signs / bad cut (re-cut from the original)       -> anchor 'junk' (holds no single slot), no reference
  split    long clip split into pieces (splits.csv)                 -> anchor 'junk' for the whole clip, no reference;
                                                                       the piece glosses are kept in `pieces`
  retaken  first take replaced by its retake                        -> handled by the retake tie (no anchor)
  unsure   no information                                           -> ignored
The latest row per clip counts (same rule as the page). n_same = how many times in a row the same choice was saved
for the clip: choosing the same label again for a flagged clip (e.g. out of recording order) confirms it.

Checks (fail-closed: a decision that fails a check is NOT used, and is listed in `problems`):
  - the clip still exists in work/v2_clips.csv or work/v2_extra_clips.csv
  - the decision's category equals the clip's current category
  - a gloss ID belongs to that category (work/v2_labels.csv / v2_extra_labels.csv gloss lists)
  - a 'split' decision has a matching row in splits.csv

usage (report only): python pipeline/reviewed.py
"""
import csv, json, os, collections

H = os.path.expanduser('~/tsl-one-s-v2')
DEC = f'{H}/review/decisions.csv'
SPL = f'{H}/review/splits.csv'
KINDS = ('gid', 'junk', 'multi', 'split', 'retaken', 'unsure')


def _clip_cats():
    cat = {}
    for f in (f'{H}/work/v2_clips.csv', f'{H}/work/v2_extra_clips.csv'):
        if os.path.exists(f):
            for r in csv.DictReader(open(f)):
                p = r['clip'].split('_')
                cat.setdefault(r['clip'], r.get('cat') or (p[1] if len(p) > 1 else ''))
    return cat


def _cat_glosses():
    g = collections.defaultdict(set)
    for f in (f'{H}/work/v2_labels.csv', f'{H}/work/v2_extra_labels.csv'):
        if os.path.exists(f):
            for r in csv.DictReader(open(f)):
                for k in ('name_gid', 'proposed_gid', 'final_gid'):
                    v = r.get(k, '')
                    if v and v.isdigit():
                        g[r['cat']].add(v)
    return g


def load(path=DEC, splits=SPL, check=True):
    """-> (decisions, problems). decisions: {clip: dict(kind, gid, cat, reviewer, time, via, pieces)}."""
    if not os.path.exists(path):
        return {}, []
    last, same = {}, collections.Counter()
    for r in csv.DictReader(open(path)):
        p = last.get(r['clip'])
        same[r['clip']] = same[r['clip']] + 1 if p is not None and p['choice'] == r['choice'] else 1
        last[r['clip']] = r
    sp = {}
    if os.path.exists(splits):
        for r in csv.DictReader(open(splits)):
            sp[r['clip']] = r
    cats = _clip_cats() if check else {}
    gl = _cat_glosses() if check else {}
    out, bad = {}, []
    for c, r in last.items():
        ch = r['choice'].strip()
        kind = 'gid' if ch.isdigit() else ch
        d = dict(kind=kind, gid=ch.zfill(4) if kind == 'gid' else '', cat=r['cat'], reviewer=r['reviewer'],
                 time=r['time'], via=r.get('via', ''), pieces=[], n_same=same[c])
        if kind not in KINDS:
            bad.append((c, f'unknown choice {ch!r}')); continue
        if kind == 'split':
            if c not in sp:
                bad.append((c, 'split decision without a splits.csv row')); continue
            d['pieces'] = [p.get('gid', '') for p in json.loads(sp[c]['pieces'])]
        if check:
            if c not in cats:
                bad.append((c, 'clip no longer exists')); continue
            if cats[c] and cats[c] != r['cat']:
                bad.append((c, f'category changed: decided in {r["cat"]}, clip is now in {cats[c]}')); continue
            if kind == 'gid' and gl and d['gid'] not in gl.get(r['cat'], set()):
                bad.append((c, f'gloss {d["gid"]} is not a gloss of category {r["cat"]}')); continue
        out[c] = d
    return out, bad


def gloss_of(d):
    """Reference label of a decision: the gloss, '' for junk/multi/split (never a reference), None = no info."""
    if d['kind'] == 'gid':
        return d['gid']
    if d['kind'] in ('junk', 'multi', 'split'):
        return ''
    return None


if __name__ == '__main__':
    dec, bad = load()
    print(f'{len(dec)} usable decisions:', dict(collections.Counter(d['kind'] for d in dec.values())))
    for c, why in bad:
        print(f'  NOT USED {c}: {why}')
