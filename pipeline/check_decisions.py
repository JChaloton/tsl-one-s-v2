"""Your review decisions as known answers: are they applied, and can the pipeline find them on its own?

usage: check_decisions.py [--quick] [--accept] [--folds 5]
Exit code 1 if any check fails (so a script or pipeline run stops).

A. Applied (fast, always run)
   - every usable gloss decision is the final label in work/v2_labels.csv / v2_extra_labels.csv, or the clip is
     back in review with a review_flag (out of order, retake conflict, not honoured)
   - junk / several signs / split decisions have no final label
   - a clip marked 'unsure' is never labelled automatically (auto / keep)
   - every decided clip is still on the review page (review/items.json)
   - decisions that cannot be used (clip gone, category changed, gloss not in category) are listed

B. Held-out test (skipped with --quick; ~1-3 min per category with decisions)
   Named clips with a gloss decision (not the ones sent back to you, and not a first take that has a retake: by
   the retake convention that clip is the wrong sign, not its slot's gloss), split into FOLDS groups by a fixed hash of the clip name. For each group the
   aligner (align_v2.align_category, same settings as the README command) runs with every OTHER decision as
   anchors / references, and the group's own answers hidden. Also once with no decisions at all ('without').
     correct        the aligner's proposal equals your answer
     silent_wrong   wrong AND it would have been labelled without review: unchanged from the file name (keep), or
                    changed with margin >= AUTO (auto-eligible), and not caught by the 'moved' rule (finalize_v2.py:
                    a proposal your decisions changed, with margin < AUTO, goes to review). This must stay 0.
   'with' vs 'without' shows what your decisions teach the aligner about the clips you have not reviewed yet.

C. Regression (with B): per-clip results are compared with the saved baseline work/decision_check/baseline.json.
   FAIL if a clip that was correct is now wrong, or a clip is newly silent_wrong. --accept saves the current result
   as the new baseline (do this after you have looked at the differences, e.g. after new decisions).
"""
import argparse, collections, csv, glob, hashlib, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reviewed as rv

H = rv.H
OUT = f'{H}/work/decision_check'
P = dict(skip=0.2, repeat=0.25, junk=0.35)   # README: align_v2.py ... --skip 0.2 --prior 0.1 (others default)
PRIOR, ROUNDS, AUTO = 0.1, 3, 0.5


def fold(c, k, group=None):
    """fixed fold of a clip; a retake group (first take + retakes) is always hidden together"""
    c = (group or {}).get(c, c)
    return int(hashlib.md5(c.encode()).hexdigest(), 16) % k


def check_applied(dec, bad):
    fails = []
    lab = {}
    for f in (f'{H}/work/v2_labels.csv', f'{H}/work/v2_extra_labels.csv'):
        for r in csv.DictReader(open(f)):
            lab[r['clip']] = r
    it = json.load(open(f'{H}/review/items.json'))
    page = {x['clip'] for x in (it['items'] if isinstance(it, dict) else it)}
    for c, d in dec.items():
        r = lab.get(c)
        if r is None:
            fails.append((c, 'not in the label tables')); continue
        if c not in page:
            fails.append((c, 'decided clip is not on the review page'))
        k = d['kind']
        if k == 'gid':
            if r['final_gid'] != d['gid'] and not (r['decision'] == 'review' and r.get('review_flag')):
                fails.append((c, f'decided {d["gid"]}, final label {r["final_gid"] or "-"} ({r["decision"]})'))
        elif k in ('junk', 'multi', 'split'):
            if r['final_gid']:
                fails.append((c, f'decided {k}, but final label {r["final_gid"]}'))
        elif k == 'unsure':
            if r['decision'] in ('auto', 'keep', 'spoken'):
                fails.append((c, f'marked unsure, but labelled automatically ({r["decision"]})'))
    flags = collections.Counter(r.get('review_flag', '') for c, r in lab.items() if c in dec and r.get('review_flag'))
    return fails, flags


def held_out(dec, folds):
    import numpy as np
    from align_v2 import align_category, load_retakes
    RT = load_retakes(f'{H}/work/v2_retakes.csv')
    group = dict(RT[0])                                         # retake -> first take
    lab = {r['clip']: r for r in csv.DictReader(open(f'{H}/work/v2_labels.csv'))}
    sent_back = {c for c, r in lab.items() if r.get('review_flag')}
    named = {}
    for f in sorted(glob.glob(f'{H}/audit_v2/pairwise/cat_*.npz')):
        clips = set(np.load(f)['clips'])
        for c, d in dec.items():
            if d['kind'] == 'gid' and c in clips and c not in sent_back and not lab.get(c, {}).get('retaken_by'):
                named[c] = f
    res = {}
    t0 = time.time()
    cats = sorted(set(named.values()))
    # progress weight of a category ~ its number of clips squared (DTW-free, but the alignment is per take)
    wt = {f: float(len(np.load(f)['clips'])) ** 1.5 for f in cats}; done_w = 0.0
    for f in cats:
        mine = [c for c, g in named.items() if g == f]
        rows = {r['clip']: r for r in align_category(f, P, ROUNDS, PRIOR, RT, {})}
        for c in mine:
            res.setdefault(c, {})['without'] = rows[c]
        for k in range(folds):
            hide = {c for c in dec if fold(c, folds, group) == k and (c in mine or group.get(c) in mine
                    or any(group.get(m) == c for m in mine))}
            if not hide:
                continue
            rows = {r['clip']: r for r in align_category(f, P, ROUNDS, PRIOR, RT, {c: d for c, d in dec.items() if c not in hide})}
            for c in hide & set(mine):
                res[c]['with'] = rows[c]
        print(f'  {os.path.basename(f)}: {len(mine)} answers, {(time.time() - t0) / 60:.1f} min', flush=True)
        done_w += wt[f]
        if os.environ.get('PIPELINE_PROGRESS'):
            print(f'progress {int(1000 * done_w / sum(wt.values()))}/1000', flush=True)
    out = {}
    for c, rr in res.items():
        ans = dec[c]['gid']
        o = dict(answer=ans, name=rr['with']['name_gid'])
        for k in ('without', 'with'):
            r = rr[k]
            ok = r['proposed_gid'] == ans
            unreviewed = (r['changed'] == '0' or r['changed'] == 0) or (r['proposed_gid'] != 'junk' and float(r['margin']) >= AUTO)
            if k == 'with' and r['proposed_gid'] != rr['without']['proposed_gid'] and float(r['margin']) < AUTO:
                unreviewed = False                              # finalize_v2.py review_flag 'moved' 
            o[k] = dict(proposed=r['proposed_gid'], margin=float(r['margin']), correct=ok, silent_wrong=(not ok) and unreviewed)
        out[c] = o
    return out


def summary(out, k):
    n = len(out)
    c = sum(o[k]['correct'] for o in out.values()); s = sum(o[k]['silent_wrong'] for o in out.values())
    sure = sum(o[k]['correct'] and o[k]['margin'] >= AUTO for o in out.values())
    return (f'{k:8s} correct {c}/{n} ({c / max(n, 1):.0%}), of these with margin >= {AUTO} (sure enough to skip '
            f'review): {sure}; silent_wrong {s}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true'); ap.add_argument('--accept', action='store_true')
    ap.add_argument('--folds', type=int, default=5)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    dec, bad = rv.load()
    failed = False
    print(f'decisions: {len(dec)} usable', dict(collections.Counter(d['kind'] for d in dec.values())))
    for c, why in bad:
        print(f'  NOT USED {c}: {why}')
    fails, flags = check_applied(dec, bad)
    print(f'A. applied: {len(dec) - len(fails)}/{len(dec)} ok; sent back to you: {dict(flags)}')
    for c, why in fails:
        print(f'  FAIL {c}: {why}')
    failed |= bool(fails)
    if not a.quick:
        print('B. held-out test (your answers hidden in turn):')
        out = held_out(dec, a.folds)
        print('  ' + summary(out, 'without')); print('  ' + summary(out, 'with'))
        for c, o in sorted(out.items()):
            if o['with']['correct'] != o['without']['correct']:
                print(f"    {'better' if o['with']['correct'] else 'WORSE '} with your other decisions: {c}: answer {o['answer']}, "
                      f"without {o['without']['proposed']} ({o['without']['margin']:.2f}), with {o['with']['proposed']} ({o['with']['margin']:.2f})")
        for c, o in sorted(out.items()):
            if not o['with']['correct']:
                w = o['with']
                print(f"    wrong {c}: answer {o['answer']}, aligner {w['proposed']} (margin {w['margin']:.2f})"
                      f"{'  SILENT (would not be reviewed)' if w['silent_wrong'] else ''}")
        json.dump(out, open(f'{OUT}/latest.json', 'w'), indent=1)
        base_f = f'{OUT}/baseline.json'
        if os.path.exists(base_f):
            base = json.load(open(base_f))
            worse = [c for c in out if c in base and base[c]['with']['correct'] and not out[c]['with']['correct']
                     and base[c]['answer'] == out[c]['answer']]
            silent = [c for c in out if out[c]['with']['silent_wrong'] and not (c in base and base[c]['with']['silent_wrong'])]
            print(f'C. regression vs baseline ({len(base)} answers): {len(worse)} were right and are now wrong, '
                  f'{len(silent)} newly silent_wrong')
            for c in worse:
                print(f'  FAIL was right, now wrong: {c} (answer {out[c]["answer"]}, now {out[c]["with"]["proposed"]})')
            for c in silent:
                print(f'  FAIL newly silent_wrong: {c}')
            failed |= bool(worse or silent)
        else:
            print('C. no baseline yet: run with --accept to save this result as the baseline')
        if a.accept:
            json.dump(out, open(base_f, 'w'), indent=1)
            print(f'   baseline saved: {base_f}')
    print('RESULT:', 'FAIL' if failed else 'PASS')
    R = dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), result='FAIL' if failed else 'PASS', n_decisions=len(dec),
             kinds=dict(collections.Counter(d['kind'] for d in dec.values())), not_used=[list(x) for x in bad],
             applied_fails=[list(x) for x in fails], sent_back=dict(flags), quick=a.quick)
    if not a.quick:
        def nums(k):
            return dict(n=len(out), correct=sum(o[k]['correct'] for o in out.values()),
                        sure=sum(o[k]['correct'] and o[k]['margin'] >= AUTO for o in out.values()),
                        silent_wrong=sum(o[k]['silent_wrong'] for o in out.values()))
        R.update(without=nums('without'), with_=nums('with'),
                 worse=[c for c, o in out.items() if o['without']['correct'] and not o['with']['correct']],
                 better=[c for c, o in out.items() if o['with']['correct'] and not o['without']['correct']],
                 regress=dict(baseline=os.path.exists(f'{OUT}/baseline.json'), was_right_now_wrong=locals().get('worse', []),
                              newly_silent=locals().get('silent', [])))
    json.dump(R, open(f'{OUT}/result.json', 'w'), indent=1)
    sys.exit(1 if failed else 0)
