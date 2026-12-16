"""Merge alignment proposals and V1 release links into one proposed-label table for the V2 clips.

usage: finalize_v2.py ALIGN.csv OUT.csv
Decision per clip (nothing is renamed; this table feeds the manifest and the review queue):
  v1_link     linked to a V1 release clip: label = published V1 label with label updates applied (audited)
  v1_reject   linked to a V1 clip that the label updates reject or flag -> review
  keep        aligner agrees with the file name
  auto        aligner changes the label with margin >= AUTO, in a category where the matcher is reliable
              (cross-signer top-1 >= MIN_TOP1), and the clip is in a run of >= MIN_RUN consecutive clips of
              the take shifted by the same number of glosses (the positional-numbering error pattern)
  review      any other change, or a clip the aligner calls junk
Retakes (align_v2.py columns retake_of / retaken_by; work/v2_retakes.csv):
  retaken     a first take that has a retake: the first take was the wrong sign, so it gets no label
              (final_gid empty); its retake carries the slot's gloss
  v1_retaken  the same, but V1 published this first take -> review (V1 stays as it is; this is for V2)
  a retake follows the rules above, with two extra checks (column retake_check):
    retake_unconfirmed  the slot's gloss differs from the retake's file name and the matcher does not rank it in
                        its top 3 for the retake -> review (never auto)
    retake_conflict     the file name and the original recording give different first takes (not tied) -> review
  Retakes are left out when the runs of equally shifted clips are counted, and get the run of their first take.
Reviewer decisions (review/decisions.csv via pipeline/reviewed.py; align_v2.py columns reviewed / anchor):
  reviewed    the reviewer's gloss is the final label (it wins over the aligner and over a V1 link; when it differs
              from the V1 label, column review_vs_v1 = 1: to be checked). Junk / several signs /
              split: decision reviewed, final_gid empty (split pieces are in review/splits.csv).
  review      (back to the reviewer, column review_flag) when the decision cannot be applied safely:
                out_of_order      the label is out of recording order with the other reviewed labels of the take;
                                  choosing the same label again confirms it
                retake_conflict   the first take and its retake were given different glosses
                not_honoured      the aligner could not give the clip its reviewed label
  moved       (review_flag 'moved') a clip you have NOT decided whose proposal your decisions changed
              (align_v2.py proposed_no_review != proposed_gid) and whose margin is below AUTO: never keep / auto.
              Found by check_decisions.py: an anchored neighbour can pull a clip back onto its (wrong) file name.
  'unsure': no label, but the clip is never labelled automatically (auto / keep -> review). pre_review_decision = what the automatic rules alone decide (the review queue keeps
  every clip it had before, so a decided clip stays reachable on the review page).
"""
import csv, sys, os, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reviewed as rv
H = os.path.expanduser('~/tsl-one-s-v2')
DEC, DEC_BAD = rv.load()
for c, why in DEC_BAD:
    print(f'decision NOT USED {c}: {why}')
AUTO = 0.5
MIN_TOP1 = 0.0   # spot checks (Animals, Emotions, Verb) showed run-based changes hold in weak categories too
MIN_RUN = 3
A = list(csv.DictReader(open(sys.argv[1])))
corr = {r['v1_clip']: r for r in csv.DictReader(open(f'{H}/release/label_updates.csv'))}
# category reliability, from the cross-signer match
acc = collections.defaultdict(list)
for r in csv.DictReader(open(f'{H}/audit_v2/full/match.csv')):
    acc[r['cat']].append(r['rank'] == '1')
acc = {c: sum(v) / len(v) for c, v in acc.items()}
# offset of each proposal in the category's gloss order, and run length of equal offsets within the take
order = collections.defaultdict(set)
for r in A:
    order[r['cat']].add(r['name_gid'])
pos = {(c, g): i for c, gs in order.items() for i, g in enumerate(sorted(gs))}
RT_RANK = 3
conflict = set()
if os.path.exists(f'{H}/work/v2_retakes.csv'):
    conflict = {r['clip'] for r in csv.DictReader(open(f'{H}/work/v2_retakes.csv')) if r['check'] == 'conflict'}
takes = collections.defaultdict(list)
for r in A:
    r.setdefault('retake_of', ''); r.setdefault('retaken_by', ''); r.setdefault('retake_rank', '')
    r['_off'] = (pos[(r['cat'], r['proposed_gid'])] - pos[(r['cat'], r['name_gid'])]) if r['proposed_gid'] != 'junk' else None
    if not r['retake_of']:                       # a retake is not a slot of the take
        takes[(r['signer'], r['cat'])].append(r)
for rs in takes.values():
    rs.sort(key=lambda r: (r['name_gid'], r['clip']))
    i = 0
    while i < len(rs):
        j = i
        while j + 1 < len(rs) and rs[j + 1]['_off'] == rs[i]['_off']:
            j += 1
        for r in rs[i:j + 1]:
            r['_run'] = j - i + 1
        i = j + 1
byc = {r['clip']: r for r in A}
for r in A:
    if r['retake_of']:
        r['_run'] = byc[r['retake_of']]['_run'] if r['retake_of'] in byc else 1
link = {}
for r in csv.DictReader(open(f'{H}/work/release_link.csv')):
    if r['dist'] and float(r['dist']) <= 1.0 and float(r['dist']) <= 0.6 * float(r['second_best_dist']):
        link[r['desktop_clip']] = r['release_clip']


def apply_review(d):
    """Overlay the reviewer's decision on the automatic one (see the docstring)."""
    v1 = d['final_gid'] if d['decision'] == 'v1_link' else ''
    d['pre_review_decision'] = d['decision']; d['review_flag'] = ''; d['review_vs_v1'] = ''
    k = DEC.get(d['clip'])
    pnr = d.get('proposed_no_review', '')
    if (not k and pnr and pnr != d['proposed_gid'] and d['decision'] in ('keep', 'auto') and d['margin'] != ''
            and float(d['margin']) < AUTO):
        d['decision'] = 'review'; d['final_gid'] = ''; d['review_flag'] = 'moved'
        return
    if k and k['kind'] == 'unsure' and d['decision'] in ('auto', 'keep'):
        d['decision'] = 'review'; d['final_gid'] = ''           # you were unsure: never labelled automatically
        return
    if not k or k['kind'] in ('unsure', 'retaken'):
        return
    anc = d.get('anchor', '')
    if k['kind'] != 'gid':                                     # junk / multi / split
        d['decision'] = 'reviewed'; d['final_gid'] = ''
        return
    flag = ''
    if anc == 'out_of_order' and k['n_same'] < 2:
        flag = 'out_of_order'
    elif anc == 'retake_conflict':
        flag = 'retake_conflict'
    elif anc not in ('out_of_order', 'unplaced') and d['proposed_gid'] != k['gid'] and not d['retaken_by']:
        flag = 'not_honoured'
    if flag:
        d['decision'] = 'review'; d['final_gid'] = ''; d['review_flag'] = flag
        return
    d['decision'] = 'reviewed'; d['final_gid'] = k['gid']
    if v1:
        d['review_vs_v1'] = int(v1 != k['gid'])


out = []
for r in A:
    rel = link.get(r['clip'])
    d = dict({k: v for k, v in r.items() if not k.startswith('_')}, offset=r['_off'] if r['_off'] is not None else '',
             run=r['_run'], cat_top1=round(acc[r['cat']], 2), v1_release_clip=rel or '', final_gid='', decision='')
    d['retake_check'] = ''
    if r['retaken_by']:
        d['decision'] = 'v1_retaken' if rel else 'retaken'; d['final_gid'] = ''
        d['aligner_agrees_v1'] = ''
        apply_review(d)
        out.append(d)
        continue
    if r['clip'] in conflict:
        d['retake_check'] = 'retake_conflict'
    elif r['retake_of'] and r['changed'] == '1' and (r['retake_rank'] == '' or int(r['retake_rank']) > RT_RANK):
        d['retake_check'] = 'retake_unconfirmed'
    if rel:
        c = corr.get(rel)
        if c and c['action'] in ('reject', 'review'):
            d['decision'] = 'v1_reject'; d['final_gid'] = ''
        else:
            d['decision'] = 'v1_link'
            d['final_gid'] = c['new_gloss_id'] if c and c['action'] == 'relabel' else rel.split('_')[2]
    elif r['changed'] == '0':
        d['decision'] = 'keep'; d['final_gid'] = r['name_gid']
    elif d['retake_check']:
        d['decision'] = 'review'
    elif (r['proposed_gid'] != 'junk' and float(r['margin']) >= AUTO and acc[r['cat']] >= MIN_TOP1
          and r['_run'] >= MIN_RUN):
        d['decision'] = 'auto'; d['final_gid'] = r['proposed_gid']
    else:
        d['decision'] = 'review'
    d['aligner_agrees_v1'] = (int(d['final_gid'] == r['proposed_gid']) if d['decision'] == 'v1_link' else '')
    apply_review(d)
    out.append(d)
with open(sys.argv[2], 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
c = collections.Counter(d['decision'] for d in out)
print(f'{len(out)} clips:', dict(c))
print('reviewer decisions applied:', sum(d['decision'] == 'reviewed' for d in out), '; sent back:',
      dict(collections.Counter(d['review_flag'] for d in out if d['review_flag'])),
      '; differ from V1:', sum(d['review_vs_v1'] == 1 for d in out))
print('retakes:', sum(1 for d in out if d['retake_of']), 'tied to', c['retaken'] + c['v1_retaken'], 'first takes;',
      'retake checks:', dict(collections.Counter(d['retake_check'] for d in out if d['retake_check'])))
ch = sum(1 for d in out if d['final_gid'] and d['final_gid'] != d['name_gid'])
print(f'labels that differ from the file name: {ch} (v1_link {sum(1 for d in out if d["decision"] == "v1_link" and d["final_gid"] != d["name_gid"])}, '
      f'auto {c["auto"]}); review queue: {c["review"] + c["v1_reject"] + c["v1_retaken"]}')
bycat = collections.defaultdict(collections.Counter)
for d in out:
    bycat[d['cat']][d['decision']] += 1
print('per category (auto / review / clips):')
print('  ' + '  '.join(f"{k}:{v['auto']}/{v['review']}/{sum(v.values())}" for k, v in sorted(bycat.items())))
