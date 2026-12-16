"""Accept a Desktop review item without review when the spoken word in the original agrees with the aligner.

usage: spoken_confirm.py              apply (run by after_review.py after finalize and label_extra)
       spoken_confirm.py --dry-run    report only, change nothing
       spoken_confirm.py --selftest   alarm test on injected faults (changes nothing)

Author decision 2026-12-07: a review item may be accepted automatically when two independent sources agree, with a
blind audit sample. The two sources: the aligner's proposal (pose matcher + recording order, align_v2.py) and the
spoken announcement in the original recording (A, raw_asr.py -> raw_verdict.py). Neither uses the other.

A clip in review (decision 'review') is accepted as decision 'spoken' (final_gid = the spoken gloss) only if ALL hold:
  - the school's verdict places the clip in one slot (d_clip, IoU >= 0.5) and the slot's ONLY objections are that
    the clip's label is still in review (plus the stale-label conflict note, since the label it was compared with
    may be an older proposal). Every other verdict reason blocks it: school gate not passed, signer of the file not
    confirmed, word unheard / unclear / ambiguous, another camera heard another gloss, retake or first take, clip
    not placed clearly, long clip, shared footage, file problems, pose problems, audit sample of the verdict
  - the spoken gloss equals the aligner's CURRENT proposal, the file's category is the clip's category, and the
    slot's signer is the clip's signer
  - you have not decided the clip (any decision, 'unsure' included), it has no review_flag, it is not part of a
    retake group, and its proposal is a gloss (not junk)
  - the signer has no other clip labelled (or about to be accepted) with that gloss
  - the original is unchanged since it was probed (size and mtime; if G: is not mounted, nothing in that school)
Audit: a fixed 3% of the clips that pass (hash of the clip name, stable between runs) stay in review, unmarked.
Block: a school is blocked (nothing accepted there; every earlier acceptance goes back to review, since this step
  starts from the fresh finalize output each run) when your decision differs from the spoken gloss on
  - any audit clip of that school, or
  - any clip you decided that would otherwise have been eligible (your decisions as known answers).
'spoken' labels are never used as references or known answers (raw_place, label_extra, build_review, the school
gate count only keep/v1_link/auto/reviewed), so the spoken word never ends up checking itself.

Outputs: work/v2_labels.csv and work/v2_extra_labels.csv updated in place (after_review.py backs them up and
restores them if any later step or check fails); work/spoken_confirm.csv (every candidate and what happened);
work/spoken_confirm.json (summary per school, shown in the Exit dialog).
"""
import csv, collections, glob, hashlib, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
H = os.path.expanduser('~/tsl-one-s-v2')
W = f'{H}/work'
AUDIT = 0.03
LABELLED = ('keep', 'v1_link', 'auto', 'reviewed', 'spoken')
LABEL_ONLY = ('label not confirmed (in review)', 'but existing clip', 'conflicts in this file: possible numbering shift')


def audited(clip, share=AUDIT):
    return int(hashlib.sha256(f'spoken:{clip}'.encode()).hexdigest()[:8], 16) / 0xffffffff < share


def other_reasons(v):
    """the verdict's objections to this slot, except the ones about the clip's own label being in review."""
    return [x for x in v['reasons'].split(' | ') if x and not any(k in x for k in LABEL_ONLY)]


def slot_ok(v):
    """-> '' if the slot itself allows an automatic label, else why not."""
    if v.get('audit') == '1':
        return 'verdict audit sample'
    if v['kind'] != 'word' or v['ambiguous'] != '0' or not v['gid']:
        return f"spoken word not clear ({v['kind']}{', ambiguous' if v['ambiguous'] != '0' else ''})"
    if v.get('b') == 'disagree':
        return f"another camera heard {v.get('b_gid')}"
    try:
        if float(v['d_iou']) < 0.5:
            return 'clip not placed clearly'
    except ValueError:
        return 'clip not placed'
    o = other_reasons(v)
    return ('verdict: ' + o[0][:120]) if o else ''


def latest_decisions(path):
    D = {}
    if os.path.exists(path):
        for r in csv.DictReader(open(path, encoding='utf-8')):
            D[r['clip']] = r['choice']
    return D


def decide(labels, extras, verdicts, decisions, source_ok=lambda rid: True, share=AUDIT):
    """labels / extras: {clip: row} (rows changed in place for accepted clips); verdicts: list of verdict rows with
    'school'; decisions: {clip: latest choice}. -> (report rows, per-school summary)"""
    allrows = {**labels, **extras}
    slots = collections.defaultdict(list)
    for v in verdicts:
        if v['d_clip']:
            slots[v['d_clip']].append(v)
    has = collections.Counter((r['signer'], r['final_gid']) for r in allrows.values()
                              if r['decision'] in LABELLED and r.get('final_gid'))
    rep, cand = [], []
    summ = collections.defaultdict(lambda: collections.Counter())
    blocked = collections.defaultdict(list)
    src_cache = {}
    for clip, r in sorted(allrows.items()):
        vs = slots.get(clip)
        if not vs:
            continue
        v = vs[0]; school = v['school']
        pre = r.get('pre_review_decision') or r['decision']
        why = ''
        if len(vs) > 1:
            why = f'placed in {len(vs)} slots'
        elif v['cat'] != r['cat']:
            why = f"file category {v['cat']} is not the clip's {r['cat']}"
        elif v.get('signer') != r['signer'] or v.get('d_signer', r['signer']) != r['signer']:
            why = f"file signer {v.get('signer') or '?'} is not the clip's {r['signer']}"
        else:
            why = slot_ok(v)
        ans = decisions.get(clip)
        # your decisions as known answers: a decided clip whose slot would have been eligible
        if ans is not None and pre == 'review' and not why and ans != 'unsure':
            if ans != v['gid']:
                blocked[school].append(f'{clip}: you chose {ans}, the spoken word is {v["gid"]}')
            summ[school]['known_answer_' + ('agree' if ans == v['gid'] else 'disagree')] += 1
        if r['decision'] != 'review':
            continue
        if not why:
            if ans is not None:
                why = 'you decided this clip'
            elif r.get('review_flag'):
                why = f"review flag {r['review_flag']}"
            elif r.get('retake_of') or r.get('retaken_by') or r.get('retake_check'):
                why = 'part of a retake group'
            elif not r.get('proposed_gid') or not r['proposed_gid'].isdigit():
                why = f"aligner proposal is {r.get('proposed_gid') or 'empty'}"
            elif r['proposed_gid'] != v['gid']:
                why = f"spoken {v['gid']} but the aligner proposes {r['proposed_gid']}"
            elif has[(r['signer'], v['gid'])]:
                why = f"signer {r['signer']} already has {v['gid']} on another clip"
            else:
                if v['rid'] not in src_cache:
                    src_cache[v['rid']] = source_ok(v['rid'])
                if src_cache[v['rid']] is not True:
                    why = f'original not checked: {src_cache[v["rid"]]}'
        row = dict(clip=clip, school=school, slot=v['slot'], spoken=v['gid'], proposed=r.get('proposed_gid', ''),
                   name_gid=r.get('name_gid', ''), outcome='skip', why=why)
        rep.append(row)
        if not why:
            cand.append((clip, r, v, row))
    # two candidates of one signer with the same gloss: neither
    twice = collections.Counter((r['signer'], v['gid']) for _, r, v, _ in cand)
    for clip, r, v, row in cand:
        school = v['school']
        if twice[(r['signer'], v['gid'])] > 1:
            row['why'] = f"two clips of signer {r['signer']} would get {v['gid']}"
        elif audited(clip, share):
            row['outcome'] = 'audit'
            ans = decisions.get(clip)
            if ans is not None and ans != 'unsure' and ans != v['gid']:
                blocked[school].append(f'audit {clip}: you chose {ans}, the spoken word is {v["gid"]}')
            summ[school]['audit_' + ('pending' if ans is None else 'agree' if ans == v['gid'] else 'disagree')] += 1
        else:
            row['outcome'] = 'accept'
    for clip, r, v, row in cand:
        school = v['school']
        if row['outcome'] == 'accept' and blocked.get(school):
            row['outcome'] = 'blocked'; row['why'] = 'school blocked: ' + blocked[school][0]
        if row['outcome'] == 'accept':
            r['decision'] = 'spoken'; r['final_gid'] = v['gid']
            if 'pre_review_decision' in r:                      # an automatic decision: off the queue and the page
                r['pre_review_decision'] = 'spoken'
        summ[school][row['outcome']] += 1
    for s, b in blocked.items():
        summ[s]['blocked_by'] = b
    return rep, {s: dict(c) for s, c in summ.items()}


def load_verdicts():
    out = []
    for p in sorted(glob.glob(f'{W}/raw/verdict/*.csv')):
        if p.endswith('_missing.csv'):
            continue
        school = os.path.basename(p)[:-4]
        for v in csv.DictReader(open(p, encoding='utf-8')):
            v['school'] = school; out.append(v)
    return out


def read(path):
    with open(path, newline='', encoding='utf-8') as fh:
        rd = csv.DictReader(fh)
        return rd.fieldnames, {r['clip']: r for r in rd}


def write(path, fields, rows):
    tmp = path + '.spoken.tmp'
    with open(tmp, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(rows.values())
    os.replace(tmp, path)


def source_checker():
    import raw_common as rc
    L = rc.load_ledger()

    def ok(rid):
        try:
            rc.check_source(rid, L); return True
        except SystemExit as e:
            return str(e)[:150]
        except OSError as e:
            return f'cannot read the original ({type(e).__name__}; is G: mounted?)'
    return ok


def main(dry):
    fl, lab = read(f'{W}/v2_labels.csv')
    fe, ext = read(f'{W}/v2_extra_labels.csv')
    V = load_verdicts()
    rep, summ = decide(lab, ext, V, latest_decisions(f'{H}/review/decisions.csv'), source_checker())
    n = collections.Counter(r['outcome'] for r in rep)
    with open(f'{W}/spoken_confirm.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=['clip', 'school', 'slot', 'spoken', 'proposed', 'name_gid', 'outcome', 'why'])
        w.writeheader(); w.writerows(rep)
    json.dump(dict(schools=summ, accepted=n['accept'], audit=n['audit'], blocked=n['blocked'], dry_run=dry,
                   verdict_schools=sorted({v['school'] for v in V})), open(f'{W}/spoken_confirm.json', 'w'), indent=1)
    if not dry:
        write(f'{W}/v2_labels.csv', fl, lab); write(f'{W}/v2_extra_labels.csv', fe, ext)
    print(f"spoken word + aligner: {n['accept']} accepted, {n['audit']} kept for the blind audit, {n['blocked']} blocked, "
          f"{n['skip']} not eligible; schools with a verdict: {len({v['school'] for v in V})}" + (' (dry run)' if dry else ''))
    for s, c in summ.items():
        for b in c.get('blocked_by', [])[:5]:
            print(f'  BLOCKED {s}: {b}')
    whys = collections.Counter(r['why'].split(':')[0].split(' (')[0] for r in rep if r['outcome'] == 'skip')
    for k, c in whys.most_common(6):
        print(f'  not eligible: {c} x {k}')
    return 0


# ---------------------------------------------------------------- alarm test
def selftest():
    """Every rule must stop its injected fault; the clean case must be accepted. Uses real rows of the label table."""
    _, lab = read(f'{W}/v2_labels.csv')
    pool = [r for r in lab.values() if r['decision'] == 'review' and r['proposed_gid'].isdigit() and not r.get('review_flag')
            and not (r.get('retake_of') or r.get('retaken_by') or r.get('retake_check'))]
    # a clip that is not an audit pick, and one that is
    base = next(r for r in pool if not audited(r['clip']))
    aud = next(r for r in pool if audited(r['clip']) and r['signer'] != base['signer'])

    def verdict_for(r, **kw):
        v = dict(school='S', slot=r['clip'] + '#0', rid='S/x/' + r['clip'], cat=r['cat'], signer=r['signer'],
                 gid=r['proposed_gid'], kind='word', ambiguous='0', b='none', b_gid='', d_clip=r['clip'], d_iou='0.9',
                 d_signer=r['signer'], audit='0',
                 reasons=f"existing clip {r['clip']} label not confirmed (in review)")
        v.update(kw); return v

    def run(rows, verdicts, dec=None, **kw):
        rows = {k: dict(v) for k, v in rows.items()}
        rep, summ = decide(rows, {}, verdicts, dec or {}, **kw)
        return {r['clip']: r for r in rep}, rows, summ

    other = next(r for r in lab.values() if r['decision'] in ('keep', 'auto') and r['signer'] == base['signer'])
    G = lambda r: {r['clip']: r}
    tests = []
    rep, rows, _ = run(G(base), [verdict_for(base)])
    tests.append(('clean case accepted', rep[base['clip']]['outcome'] == 'accept' and rows[base['clip']]['decision'] == 'spoken'))
    for name, kw in [('gate not passed', dict(reasons=verdict_for(base)['reasons'] + ' | school gate not passed (x)')),
                     ('signer not confirmed', dict(reasons='signer of the file not confirmed (proposed)')),
                     ('retake slot', dict(reasons='retake: never automatic')),
                     ('word unclear', dict(kind='uncertain')),
                     ('word ambiguous', dict(ambiguous='1')),
                     ('other camera disagrees', dict(b='disagree', b_gid='0001')),
                     ('placed unclearly', dict(d_iou='0.3')),
                     ('verdict audit slot', dict(audit='1')),
                     ('spoken differs from aligner', dict(gid='9998')),
                     ('other category', dict(cat='99')),
                     ('other signer', dict(signer='77'))]:
        rep, rows, _ = run(G(base), [verdict_for(base, **kw)])
        tests.append((name, rep[base['clip']]['outcome'] != 'accept' and rows[base['clip']]['decision'] == 'review'))
    rep, rows, _ = run(G(base), [verdict_for(base), verdict_for(base, slot='2')])
    tests.append(('placed in two slots', rep[base['clip']]['outcome'] != 'accept'))
    for name, dec in [('you decided it', {base['clip']: base['proposed_gid']}), ('you said unsure', {base['clip']: 'unsure'})]:
        rep, rows, _ = run(G(base), [verdict_for(base)], dec)
        tests.append((name, rows[base['clip']]['decision'] == 'review'))
    for name, ch in [('review flag', dict(review_flag='moved')), ('retake group', dict(retake_of='x')), ('junk proposal', dict(proposed_gid='junk'))]:
        b2 = dict(base, **ch)
        rep, rows, _ = run(G(b2), [verdict_for(base)])
        tests.append((name, rows[base['clip']]['decision'] == 'review'))
    o2 = dict(other, final_gid=base['proposed_gid'])
    rep, rows, _ = run({base['clip']: base, other['clip']: o2}, [verdict_for(base)])
    tests.append(('signer already has the gloss', rows[base['clip']]['decision'] == 'review'))
    twin = dict(base, clip=base['clip'] + '_twin')
    rep, rows, _ = run({base['clip']: base, twin['clip']: twin}, [verdict_for(base), verdict_for(twin, slot='t')])
    tests.append(('two clips would get one gloss', all(r['decision'] == 'review' for r in rows.values())))
    rep, rows, _ = run(G(base), [verdict_for(base)], source_ok=lambda rid: 'STOP: changed')
    tests.append(('original changed', rows[base['clip']]['decision'] == 'review'))
    # audit: the audit pick stays in review; a wrong audit answer blocks the whole school
    both = {base['clip']: base, aud['clip']: aud}
    rep, rows, _ = run(both, [verdict_for(base), verdict_for(aud)])
    tests.append(('audit pick stays in review', rep[aud['clip']]['outcome'] == 'audit' and rows[aud['clip']]['decision'] == 'review'
                  and rows[base['clip']]['decision'] == 'spoken'))
    rep, rows, summ = run(both, [verdict_for(base), verdict_for(aud)], {aud['clip']: '0001' if aud['proposed_gid'] != '0001' else '0002'})
    tests.append(('wrong audit answer blocks the school', rows[base['clip']]['decision'] == 'review' and summ['S'].get('blocked_by')))
    rep, rows, _ = run(both, [verdict_for(base), verdict_for(aud)], {aud['clip']: aud['proposed_gid']})
    tests.append(('right audit answer does not block', rows[base['clip']]['decision'] == 'spoken'))
    kn = dict(aud, decision='reviewed', pre_review_decision='review', final_gid='0001')
    rep, rows, summ = run({base['clip']: base, aud['clip']: kn}, [verdict_for(base), verdict_for(aud)],
                          {aud['clip']: '0001' if aud['proposed_gid'] != '0001' else '0002'})
    tests.append(('a decided clip contradicting the spoken word blocks the school', rows[base['clip']]['decision'] == 'review'))
    bad = [n for n, ok in tests if not ok]
    for n, ok in tests:
        print(f"  {'ok    ' if ok else 'MISSED'} {n}")
    print('SELFTEST:', 'FAIL ' + ', '.join(bad) if bad else f'PASS ({len(tests)} tests)')
    return 1 if bad else 0


if __name__ == '__main__':
    if '--selftest' in sys.argv:
        sys.exit(selftest())
    sys.exit(main('--dry-run' in sys.argv))
