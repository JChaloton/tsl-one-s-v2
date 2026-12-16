"""Prioritised review list -> work/v2_review_queue.csv (was an inline step; saved as a script 2026-12-06).

usage: review_queue.py [LABELS.csv] [OUT.csv]     (defaults: work/v2_labels.csv, work/v2_review_queue.csv)
Every clip whose decision is 'review', 'v1_reject' or 'v1_retaken' goes in, with a priority and a reason:
  1  V1 clip rejected/flagged in the label updates                      (v1_reject)
  1  retake problems (see finalize_v2.py: retake_check)    (review with a retake_check)
  1  V1 published a first take that a retake replaces      (v1_retaken)
  2  aligner found no gloss slot                           (proposal 'junk')
  1  part of a shifted run (run >= 3)
  3  isolated disagreement
  1  a reviewer decision that could not be applied (finalize_v2.py review_flag): out of recording order,
     first take and retake given different glosses, or not honoured by the aligner -> please look again
A clip the reviewer has decided always stays in the queue (column reviewed, from align_v2.py), so it can still be
found and changed on the page.
"""
import csv, os, sys

H = os.path.expanduser('~/tsl-one-s-v2')
src = sys.argv[1] if len(sys.argv) > 1 else f'{H}/work/v2_labels.csv'
out = sys.argv[2] if len(sys.argv) > 2 else f'{H}/work/v2_review_queue.csv'
FLAG_REASON = {
    'out_of_order': 'your label is out of recording order with your other labels in this take: check it (choose the same label again to confirm)',
    'retake_conflict': 'you gave the first take and its retake different glosses: check both takes',
    'not_honoured': 'your label could not be placed in the take: check it',
    'moved': 'your decisions on nearby clips changed this label, but the margin is low: check it',
    'gloss_twice': 'this signer has the same gloss on another clip too (a second take or a wrong label): check both',
}
COLS = ['priority', 'reason', 'clip', 'signer', 'cat', 'name_gid', 'name_gloss', 'proposed_gid', 'proposed_gloss',
        'margin', 'offset', 'run', 'cat_top1']
RETAKE_REASON = {
    'retake_unconfirmed': 'retake: the matcher does not confirm the gloss of its slot (check both takes)',
    'retake_conflict': 'retake: file name and original recording give different first takes',
}
rows = []
for r in csv.DictReader(open(src)):
    d = r.get('pre_review_decision') or r['decision']
    flag = r.get('review_flag', '')
    mine = r.get('reviewed', '') not in ('', 'unsure')
    if d not in ('review', 'v1_reject', 'v1_retaken') and not flag and not mine:
        continue
    chk = r.get('retake_check', '')
    if flag:
        p, why = 1, FLAG_REASON[flag]
    elif mine and d not in ('review', 'v1_reject', 'v1_retaken'):
        p, why = 3, 'already decided by you (kept here so the decision can be changed)'
    elif d == 'v1_reject':
        p, why = 1, 'V1 clip rejected/flagged in the label updates'
    elif d == 'v1_retaken':
        p, why = 1, 'V1 published this first take, but a retake of it exists (was the V1 clip the wrong sign?)'
    elif chk in RETAKE_REASON:
        p, why = 1, RETAKE_REASON[chk]
    elif r['proposed_gid'] == 'junk':
        p, why = 2, 'aligner found no gloss slot (extra take, fragment or merged signs)'
    elif r['run'] and int(r['run']) >= 3:
        p, why = 1, 'part of a shifted run (likely real), low margin'
    else:
        p, why = 3, 'isolated disagreement (often matcher noise, esp. handshape categories)'
    if r.get('retake_of'):
        why += f' [retake of {r["retake_of"]}]'
    rows.append(dict({k: r.get(k, '') for k in COLS}, priority=p, reason=why))
rows.sort(key=lambda r: (r['priority'], r['cat'], r['signer'], r['clip']))
with open(out, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=COLS); w.writeheader(); w.writerows(rows)
import collections
print(out, len(rows), 'clips;', dict(collections.Counter((r['priority'], r['reason'].split(' [')[0]) for r in rows)))
