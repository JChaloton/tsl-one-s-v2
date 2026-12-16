"""One gloss once per signer: a gloss labelled on two or more clips of one signer goes back to review.

usage: gloss_once.py              apply (after_review.py, after spoken_confirm.py and before review_queue.py)
       gloss_once.py --dry-run    report only
       gloss_once.py --selftest   alarm test on injected cases (changes nothing)

Rule (RAW_PIPELINE_SAFETY.md, Step 5: "a gloss accepted twice for one signer (not a retake) -> review both"; the
originals pipeline already did this, the Desktop label tables did not until 2026-12-07):
  labelled = decision keep / auto / v1_link / spoken / reviewed, with a final gloss
  for each signer x gloss labelled on more than one clip:
    - your own decisions ('reviewed') stand;
    - every AUTOMATIC label in the group goes back to review (decision 'review', no final gloss,
      review_flag 'gloss_twice'), whether or not you decided another clip of the group
  So a group with only your decisions is left as you made it; anything automatic that collides is never silent.
Retakes are not affected: a retaken first take has no label (decision 'retaken').
After applying, the step re-counts: an automatic label that still shares its gloss with another clip of the signer
fails the step (exit 1), so after_review.py restores the previous labels.
Outputs: work/v2_labels.csv, work/v2_extra_labels.csv updated in place; work/gloss_once.csv (every group).
"""
import collections, csv, os, sys

H = os.path.expanduser('~/tsl-one-s-v2')
W = f'{H}/work'
LABELLED = ('keep', 'auto', 'v1_link', 'spoken', 'reviewed')


def groups(rows):
    g = collections.defaultdict(list)
    for c, r in rows.items():
        if r['decision'] in LABELLED and r.get('final_gid'):
            g[(r['signer'], r['final_gid'])].append(c)
    return {k: v for k, v in g.items() if len(v) > 1}


def apply(rows):
    """rows: {clip: row} of both tables (changed in place). -> report rows"""
    rep = []
    for (s, gid), clips in sorted(groups(rows).items()):
        mine = [c for c in clips if rows[c]['decision'] == 'reviewed']
        auto = [c for c in clips if rows[c]['decision'] != 'reviewed']
        for c in auto:
            r = rows[c]
            rep.append(dict(signer=s, gid=gid, clip=c, was=r['decision'], others=' '.join(x for x in clips if x != c),
                            action='to review'))
            r['decision'] = 'review'; r['final_gid'] = ''; r['review_flag'] = 'gloss_twice'
        for c in mine:
            rep.append(dict(signer=s, gid=gid, clip=c, was='reviewed', others=' '.join(x for x in clips if x != c),
                            action='kept (your decision)'))
    return rep


def remaining(rows):
    """automatic labels that still share a gloss with another clip of the same signer (must be none)."""
    return [c for v in groups(rows).values() for c in v if rows[c]['decision'] != 'reviewed']


def read(path):
    with open(path, newline='', encoding='utf-8') as fh:
        rd = csv.DictReader(fh)
        return rd.fieldnames, {r['clip']: r for r in rd}


def write(path, fields, rows):
    tmp = path + '.gloss_once.tmp'
    with open(tmp, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(rows.values())
    os.replace(tmp, path)


def main(dry):
    fl, lab = read(f'{W}/v2_labels.csv')
    fe, ext = read(f'{W}/v2_extra_labels.csv')
    for f in (fl, fe):
        if 'review_flag' not in f:
            sys.exit('a label table has no review_flag column; nothing changed')
    both = {**lab, **ext}                                       # same row objects: changes reach lab / ext
    rep = apply(both)
    left = remaining(both)
    with open(f'{W}/gloss_once.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=['signer', 'gid', 'clip', 'was', 'others', 'action'])
        w.writeheader(); w.writerows(rep)
    n = collections.Counter(r['action'] for r in rep)
    print(f"one gloss per signer: {n['to review']} automatic label(s) sent to review, {n['kept (your decision)']} of your "
          f"decisions kept; groups {len({(r['signer'], r['gid']) for r in rep})}" + (' (dry run)' if dry else ''))
    if left:
        print(f'FAIL: {len(left)} automatic label(s) still share a gloss with another clip of the signer: {left[:5]}')
        return 1
    if not dry:
        write(f'{W}/v2_labels.csv', fl, lab); write(f'{W}/v2_extra_labels.csv', fe, ext)
    return 0


def selftest():
    def R(c, s, g, d):
        return dict(clip=c, signer=s, final_gid=g, decision=d, review_flag='')
    cases = [
        ('two automatic -> both to review', [R('a', '01', '0001', 'keep'), R('b', '01', '0001', 'auto')], {'a': 'review', 'b': 'review'}),
        ('yours + automatic -> automatic to review', [R('a', '01', '0001', 'reviewed'), R('b', '01', '0001', 'v1_link')],
         {'a': 'reviewed', 'b': 'review'}),
        ('two of yours -> kept', [R('a', '01', '0001', 'reviewed'), R('b', '01', '0001', 'reviewed')], {'a': 'reviewed', 'b': 'reviewed'}),
        ('spoken + keep -> both to review', [R('a', '01', '0001', 'spoken'), R('b', '01', '0001', 'keep')], {'a': 'review', 'b': 'review'}),
        ('different signers -> untouched', [R('a', '01', '0001', 'keep'), R('b', '02', '0001', 'keep')], {'a': 'keep', 'b': 'keep'}),
        ('retaken first take -> untouched', [R('a', '01', '0001', 'keep'), R('b', '01', '', 'retaken')], {'a': 'keep', 'b': 'retaken'}),
        ('three automatic -> all to review', [R('a', '01', '0001', 'keep'), R('b', '01', '0001', 'auto'), R('c', '01', '0001', 'auto')],
         {'a': 'review', 'b': 'review', 'c': 'review'}),
    ]
    bad = []
    for name, rs, want in cases:
        rows = {r['clip']: r for r in rs}
        apply(rows)
        got = {c: r['decision'] for c, r in rows.items()}
        ok = got == want and not remaining(rows) and all(not r['final_gid'] for r in rows.values() if r['decision'] == 'review')
        print(f"  {'ok    ' if ok else 'MISSED'} {name}" + ('' if ok else f'  got {got}'))
        if not ok:
            bad.append(name)
    print('SELFTEST:', 'FAIL ' + ', '.join(bad) if bad else f'PASS ({len(cases)} cases)')
    return 1 if bad else 0


if __name__ == '__main__':
    if '--selftest' in sys.argv:
        sys.exit(selftest())
    sys.exit(main('--dry-run' in sys.argv))
