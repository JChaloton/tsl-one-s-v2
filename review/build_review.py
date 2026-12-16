"""Build the item list for the review tool (review/items.json).

Items: every clip in work/v2_review_queue.csv (named clips) and every 'review' clip in work/v2_extra_labels.csv.
For each item:
  candidates  up to 5 glosses: the aligner's proposal, the file-name gloss, then the clip's best-matching
              glosses; each with the closest other-signer reference clip (labels: keep / v1_link / auto)
  prev / next the neighbouring clips of the same take in recording order, with their current label
  run         id shared by consecutive queue clips of a take with the same shift (accept-all button)
  retake      for a retake or a first take that has one (work/v2_retakes.csv): the whole group with the current
              labels, so the page can show the first take next to its retake(s). A retake is not a slot of the
              take, so its neighbours are those of its first take.
usage: build_review.py
"""
import csv, collections, json, os
import numpy as np

H = os.path.expanduser('~/tsl-one-s-v2')
K = 3
lab = {r['clip']: r for r in csv.DictReader(open(f'{H}/work/v2_labels.csv'))}
ext = {r['clip']: r for r in csv.DictReader(open(f'{H}/work/v2_extra_labels.csv'))}
queue = list(csv.DictReader(open(f'{H}/work/v2_review_queue.csv')))
cats = [l.strip() for l in open(f'{H}/pipeline/categories.txt') if l.strip()]
catname = {c.split('_', 1)[0].zfill(2): c.split('_', 1)[1] for c in cats}
import statistics
LONG_X, LONG_MIN = 3, 250       # 'long' = more than 3x the category median and more than 250 frames
nfr, bycat = {}, collections.defaultdict(list)
for r in csv.DictReader(open(f'{H}/work/v2_clips.csv')):
    p = r['clip'].split('_'); c = r['cat'] or (p[1] if len(p) > 1 else '')
    if r['n_frames'] and r['status'] != 'dup':
        nfr[r['clip']] = int(r['n_frames'])
        if c:
            bycat[c].append(int(r['n_frames']))
catmed = {c: statistics.median(v) for c, v in bycat.items()}


def is_long(c, cat):
    return nfr.get(c, 0) > max(LONG_MIN, LONG_X * catmed.get(cat, 66))


gname = {}
for r in lab.values():
    gname[(r['cat'], r['name_gid'])] = r['name_gloss']


RT = {r['clip']: r for r in csv.DictReader(open(f'{H}/work/v2_retakes.csv'))} if os.path.exists(f'{H}/work/v2_retakes.csv') else {}
group = collections.defaultdict(list)          # first take -> retakes tied to it by the aligner (in order)
for c, r in lab.items():
    if r.get('retake_of'):
        group[r['retake_of']].append(c)
for b in group:
    group[b].sort(key=lambda c: int(RT[c]['n']) if c in RT and RT[c]['n'] else 0)


def cur_label(c):
    """current best label of any clip: final label, else proposal/name (marked)."""
    if c in lab:
        r = lab[c]
        if r['decision'] in ('retaken', 'v1_retaken'):
            return '', f'first take, replaced by retake {r.get("retaken_by", "")}'
        if r['final_gid']:
            return r['final_gid'], r['decision']
        return r['name_gid'], 'name (in review)'
    r = ext.get(c, {})
    if r.get('final_gid'):
        return r['final_gid'], r['decision']
    return r.get('proposed_gid') or '', 'proposal (in review)'


def ref_labels(rc):
    return np.array([lab[c]['final_gid'] if lab[c]['decision'] in ('keep', 'v1_link', 'auto', 'reviewed') else '' for c in rc])


def scores(Drow, rg, rs, signer, glosses):
    out = {}
    other = rs != signer
    for g in glosses:
        m = np.where((rg == g) & other)[0]
        if len(m):
            d = Drow[m]; o = np.argsort(d)[:K]
            out[g] = (float(d[o].mean()), m[o[0]])
    return out


# take order for neighbours
take = collections.defaultdict(list)
for c, r in lab.items():
    if r.get('retake_of'):
        continue                                   # a retake is not a slot of the take
    p = c.split('_'); suf = int(p[3]) if len(p) > 3 and p[3].isdigit() else 0
    take[(r['signer'], r['cat'], 'named')].append(((r['name_gid'], suf, c), c))
for c, r in ext.items():
    if r['kind'] == 'segment':
        take[(r['signer'], r['cat'], 'segment')].append(((int(r['vid']) if r.get('vid') else 0, int(r['order'] or 0), c), c))
    elif r['kind'] == 'placeholder':
        take[(r['signer'], r['cat'], 'placeholder')].append(((int(r['order'] or 0), 0, c), c))
nb = {}
for k, v in take.items():
    v.sort()
    cl = [c for _, c in v]
    for i, c in enumerate(cl):
        nb[c] = (cl[i - 1] if i else None, cl[i + 1] if i + 1 < len(cl) else None)
# segments: order column is the position in the aligned take; sort by it
for k in [k for k in take if k[2] == 'segment']:
    cl = sorted((c for _, c in take[k]), key=lambda c: int(ext[c]['order'] or 0))
    for i, c in enumerate(cl):
        nb[c] = (cl[i - 1] if i else None, cl[i + 1] if i + 1 < len(cl) else None)

for b, rts in group.items():
    for c in rts:
        nb[c] = nb.get(b, (None, None))


def retake_info(c):
    """the retake group of clip c, or None."""
    r = lab.get(c, {})
    b = r.get('retake_of') or (c if c in group else '')
    if not b:
        e = RT.get(c)
        if e and e['check'] in ('conflict', 'no_base'):
            return dict(role='retake', first=None, members=[], check=e['check'], note=e['note'], how=e['how'])
        return None
    def m(x, role):
        g, how = cur_label(x)
        return dict(clip=x, role=role, label=g, how=how, n_frames=nfr.get(x, 0),
                    latest=int(lab.get(b, {}).get('retaken_by') == x))
    e = RT.get(c if c != b else group[b][-1], {})
    return dict(role='first take' if c == b else 'retake', first=b,
                members=[m(b, 'first take')] + [m(x, 'retake') for x in group[b]],
                check=lab.get(c, {}).get('retake_check', ''), note=e.get('note', ''), how=e.get('how', ''),
                rank=lab.get(group[b][-1], {}).get('retake_rank', ''))


def pre(r):
    """the automatic decision (before the reviewer's own decisions were applied): keeps a decided clip on the page"""
    return r.get('pre_review_decision') or r['decision']


items = []
qbycat = collections.defaultdict(list)
for q in queue:
    qbycat[q['cat']].append(('named', q))
queued = {q['clip'] for q in queue}
for c, r in lab.items():
    if pre(r) in ('keep', 'v1_link', 'auto') and c not in queued and is_long(c, r['cat']):
        qbycat[r['cat']].append(('long', r))
for r in ext.values():
    if 'review' in (pre(r), r['decision']) or r.get('reviewed'):      # decided extras stay on the page
        if r['cat']:
            qbycat[r['cat']].append(('extra', r))
            continue
    if 'review' in (pre(r), r['decision']) or r.get('reviewed'):
        items.append(dict(n_frames=nfr.get(r['clip'], 0), cat_median=0, long=0, clip=r['clip'], signer=r['signer'], cat='', cat_name='', source=r['kind'], priority=3,
                          reason='no usable name or pose: choose category and gloss by hand', name_gid='', proposed_gid='',
                          margin='', candidates=[], prev=None, next=None, run=''))
for cat, qs in sorted(qbycat.items()):
    z = np.load(f'{H}/audit_v2/pairwise/cat_{cat}.npz'); rc = list(z['clips']); D = z['D']
    ix = {c: i for i, c in enumerate(rc)}
    rg = ref_labels(rc); rs = np.array([lab[c]['signer'] for c in rc])
    glosses = sorted({lab[c]['name_gid'] for c in rc})
    xz = np.load(f'{H}/audit_v2/extra_dist/cat_{cat}.npz') if os.path.exists(f'{H}/audit_v2/extra_dist/cat_{cat}.npz') else None
    xix = {c: i for i, c in enumerate(xz['xclips'])} if xz is not None else {}
    for src, r in qs:
        c = r['clip']
        if src == 'named':
            row = D[ix[c]]
            source = 'named'; pr = int(r['priority']); reason = r['reason']
        elif src == 'long':
            if c not in ix:
                continue
            row = D[ix[c]]
            source = 'named'; pr = 2
            reason = ('very long clip: may contain several signs (' + {'keep': 'the aligner agreed with the file name',
                      'v1_link': 'linked to a V1 clip; V1 stays unchanged, this only affects V2',
                      'auto': 'the aligner relabelled it automatically'}[pre(r)] + ')')
        else:
            if c not in xix:
                continue
            row = xz['Dr'][xix[c]]
            source = r['kind'] if r['status'] != 'need_proc' else 'need_proc'
            if r.get('review_flag') == 'gloss_twice':
                pr, reason = 1, 'this signer has the same gloss on another clip too (a second take or a wrong label): check both'
            elif r['proposed_gid'] == 'junk':
                pr, reason = 2, 'unnamed piece: no gloss slot in the take (fragment / extra take?)'
            elif r['kind'] == 'segment':
                pr, reason = 1, 'unnamed piece: proposal from the take order, low margin'
            elif r['kind'] == 'placeholder':
                pr, reason = 3, 'placeholder 9999: proposal favours glosses the signer is missing'
            else:
                pr, reason = 3, 'Need processing / odd name: best match differs from the file name'
        sc = scores(row, rg, rs, r['signer'], glosses)
        order = sorted(sc, key=lambda g: sc[g][0])
        cand = []
        for g in [r['proposed_gid'], r.get('name_gid', '')] + order:
            if g and g != 'junk' and g not in cand and g in glosses:
                cand.append(g)
            if len(cand) >= 5:
                break
        best = sc[order[0]][0] if order else 1
        cands = [dict(gid=g, gloss=gname.get((cat, g), ''), ref=rc[sc[g][1]] if g in sc else None,
                      score=round(float(np.log(sc[g][0] / best)), 3) if g in sc else None,
                      tags=[t for t, ok in (('proposal', g == r['proposed_gid']), ('file name', g == r.get('name_gid')),
                                            ('best match', order and g == order[0])) if ok]) for g in cand]
        p, n = nb.get(c, (None, None))
        items.append(dict(n_frames=nfr.get(c, 0), cat_median=int(catmed.get(cat, 0)), long=int(is_long(c, cat)), clip=c, signer=r['signer'], cat=cat, cat_name=catname.get(cat, ''), source=source, priority=pr,
                          reason=reason, name_gid=r.get('name_gid', ''), name_gloss=gname.get((cat, r.get('name_gid', '')), ''),
                          proposed_gid=r['proposed_gid'], margin=r['margin'], offset=r.get('offset', ''),
                          candidates=cands,
                          prev=dict(clip=p, label=cur_label(p)[0], how=cur_label(p)[1]) if p else None,
                          next=dict(clip=n, label=cur_label(n)[0], how=cur_label(n)[1]) if n else None, run='',
                          retake=retake_info(c)))
# runs: consecutive named queue items of one take with the same nonzero offset
byk = collections.defaultdict(list)
for it in items:
    if it['source'] == 'named' and it['offset'] not in ('', '0'):
        byk[(it['signer'], it['cat'])].append(it)
for (s, c), its in byk.items():
    pos = {cl: i for i, (_, cl) in enumerate(sorted(take[(s, c, 'named')]))}
    its = [it for it in its if it['clip'] in pos and not it.get('retake')]     # retake groups are decided one by one
    its.sort(key=lambda it: pos[it['clip']])
    i = 0
    while i < len(its):
        j = i
        while (j + 1 < len(its) and its[j + 1]['offset'] == its[i]['offset']
               and pos[its[j + 1]['clip']] == pos[its[j]['clip']] + 1):
            j += 1
        if j > i:
            for it in its[i:j + 1]:
                it['run'] = f'{s}_{c}_{its[i]["clip"]}'
        i = j + 1
# safeguard: every long clip must be in the queue (otherwise it would silently keep one label)
have = {it['clip'] for it in items}
clipcat = {r['clip']: (r['cat'], r['signer'], r['status']) for r in csv.DictReader(open(f'{H}/work/v2_clips.csv'))}
for c, (cat, sg, st) in clipcat.items():
    if c in have or st == 'dup' or not cat or not is_long(c, cat):
        continue
    p_, n_ = nb.get(c, (None, None))
    items.append(dict(n_frames=nfr.get(c, 0), cat_median=int(catmed.get(cat, 0)), long=1, clip=c, signer=sg, cat=cat,
                      cat_name=catname.get(cat, ''), source='need_proc' if st == 'need_proc' else 'other', priority=2,
                      reason='very long clip that was not otherwise in the queue: may contain several signs',
                      name_gid='', name_gloss='', proposed_gid='', margin='', offset='', candidates=[],
                      prev=dict(clip=p_, label=cur_label(p_)[0], how=cur_label(p_)[1]) if p_ else None,
                      next=dict(clip=n_, label=cur_label(n_)[0], how=cur_label(n_)[1]) if n_ else None, run='',
                      retake=retake_info(c)))
    have.add(c)
missing = [c for c, (cat, sg, st) in clipcat.items() if st != 'dup' and cat and is_long(c, cat) and c not in have]
assert not missing, f'long clips missing from the queue: {missing}'
glossbook = collections.defaultdict(list)
for (c, g), nme in sorted(gname.items()):
    glossbook[c].append([g, nme])
items.sort(key=lambda it: (it['priority'], it['cat'], it['signer'], it['clip']))
json.dump(dict(items=items, glossbook=glossbook, catname=catname), open(f'{H}/review/items.json', 'w'), ensure_ascii=False)
print(len(items), 'items;', dict(collections.Counter((it['priority'], it['source']) for it in items)))
print('long clips:', sum(it['long'] for it in items))
prop = f'{H}/work/split_proposals.json'
if os.path.exists(prop):
    P = json.load(open(prop))['clips']
    nop = [it['clip'] for it in items if it['long'] and it['clip'] not in P]
    print('long clips without a split proposal (Trim panel not available; run pipeline/split_long.py):', len(nop), nop[:10])
print('runs:', len({it['run'] for it in items if it['run']}), 'covering', sum(1 for it in items if it['run']), 'items')
print('retake items:', dict(collections.Counter((it['retake']['role'], it['retake']['check'] or 'ok') for it in items if it.get('retake'))))
# safeguard: a retake is decided on its own page (with its first take shown), never through an accept-all run
assert not any(it['run'] and it.get('retake') for it in items), 'a retake item is in an accept-all run'
