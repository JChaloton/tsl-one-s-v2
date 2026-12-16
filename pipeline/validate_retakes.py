"""Check the retake groups after review -> work/retake_check.csv (and a summary on screen).

usage: validate_retakes.py
A retake is a sign recorded again because the first take was the wrong sign: the retake carries the gloss of the
first take's slot and the first take gets no label. For every group (work/v2_labels.csv: retake_of / retaken_by),
the current label of each member is the latest review decision (review/decisions.csv), else the pipeline label.
Problems reported:
  different_gloss    the first take and its retake are labelled with different glosses (one of them is wrong,
                     or the take was named by position and the slot is a third gloss)
  same_gloss_kept    the first take is kept with the same gloss as its retake (the wrong sign kept as a 2nd clip)
  slot_empty         the first take is replaced but no retake of it has a gloss (junk / multi / unsure)
  pending            the same, because the retake is still waiting in the review queue (not a problem yet)
  retake_dup         the retake's gloss is also the label of another clip of the same signer (not in the group)
  v1_first_take      V1 published the first take (V1 stays as is; listed for the author)
  unconfirmed        retake_check from finalize_v2.py still open (no review decision yet)
  conflict / no_base groups from work/v2_retakes.csv that could not be tied (listed for information)
"""
import csv, os, collections

H = os.path.expanduser('~/tsl-one-s-v2')
L = {r['clip']: r for r in csv.DictReader(open(f'{H}/work/v2_labels.csv'))}
RT = {r['clip']: r for r in csv.DictReader(open(f'{H}/work/v2_retakes.csv'))}
dec = {}
if os.path.exists(f'{H}/review/decisions.csv'):
    for r in csv.DictReader(open(f'{H}/review/decisions.csv')):
        dec[r['clip']] = r['choice']
NOGLOSS = {'junk', 'multi', 'unsure', 'retaken', 'split', ''}


def label(c):
    """-> (label, source)"""
    if c in dec:
        return dec[c], 'review'
    if c not in L:
        return '', 'extra clip (see v2_extra_labels.csv)'
    r = L[c]
    if r['decision'] in ('retaken', 'v1_retaken'):
        return 'retaken', 'pipeline'
    if r['decision'] == 'review':
        return '', 'undecided'
    return r['final_gid'], 'pipeline'


group = collections.defaultdict(list)
for c, r in L.items():
    if r.get('retake_of'):
        group[r['retake_of']].append(c)
by_signer = collections.defaultdict(dict)       # (signer, cat) -> {gloss: [clips]}
for c in L:
    g, _ = label(c)
    if g not in NOGLOSS:
        by_signer[(L[c]['signer'], L[c]['cat'])].setdefault(g, []).append(c)
out = []
for b, rts in sorted(group.items()):
    fb, sb = label(b)
    labs = [(c, *label(c)) for c in rts]
    glossed = [(c, g) for c, g, _ in labs if g not in NOGLOSS]
    probs = []
    if fb not in NOGLOSS:
        if any(g == fb for _, g in glossed):
            probs.append('same_gloss_kept')
        elif glossed:
            probs.append('different_gloss')
    if fb == 'retaken' and not glossed:
        probs.append('pending' if all(s == 'undecided' for _, _, s in labs) else 'slot_empty')
    for c, g in glossed:
        other = [x for x in by_signer[(L[b]['signer'], L[b]['cat'])].get(g, []) if x != c and x != b and x not in rts]
        if other:
            probs.append(f'retake_dup:{c}={g} also {"+".join(other)}')
    if L[b]['decision'] == 'v1_retaken' or L[b]['v1_release_clip']:
        probs.append('v1_first_take')
    if any(L[c]['retake_check'] and c not in dec for c in rts):
        probs.append('unconfirmed')
    if probs:
        out.append(dict(first_take=b, first_label=f'{fb} ({sb})',
                        retakes=' '.join(f'{c}={g or "?"} ({s})' for c, g, s in labs),
                        aligner_slot=L[b]['proposed_gid'], problems=' '.join(probs)))
for c, e in RT.items():
    if e['check'] in ('conflict', 'no_base'):
        out.append(dict(first_take=e['base'], first_label='', retakes=f'{c}={label(c)[0] or "?"} ({label(c)[1]})',
                        aligner_slot=L.get(c, {}).get('proposed_gid', ''), problems=e['check'] + ': ' + e['note']))
path = f'{H}/work/retake_check.csv'
with open(path, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=['first_take', 'first_label', 'retakes', 'aligner_slot', 'problems'])
    w.writeheader(); w.writerows(out)
cnt = collections.Counter(p.split(':')[0] for r in out for p in r['problems'].split() if not p.startswith(('(', 'no ', 'first')))
print(f'{len(group)} retake groups; {path}: {len(out)} rows')
for k in ['different_gloss', 'same_gloss_kept', 'slot_empty', 'pending', 'retake_dup', 'v1_first_take', 'unconfirmed', 'conflict', 'no_base']:
    print(f'  {k:16s} {cnt.get(k, 0)}')
for r in out:
    if any(p in r['problems'] for p in ('different_gloss', 'same_gloss_kept', 'slot_empty')) and 'review' in r['first_label'] + r['retakes']:
        print('  reviewed:', r['first_take'], r['first_label'], '|', r['retakes'], '| slot', r['aligner_slot'], '|', r['problems'])
