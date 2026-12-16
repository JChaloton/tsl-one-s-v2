"""After review: re-check everything and write the final table of signs cut from the originals.

usage: raw_validate.py SCHOOL [SCHOOL ...]
Inputs: work/raw/verdict/<school>.csv, review/raw_decisions.csv (latest row per slot), work/raw/review_catch.json,
work/raw/signer/<school>.csv (re-read now, so a later signer change is seen), the ledger.
Outputs
  work/raw/final/<school>.csv   one row per accepted sign: name, rid, start_f, end_f, fps, signer, cat, gid,
                                how (keep = existing clip confirmed by the spoken word / new = automatic /
                                reviewed), existing_clip, evidence (A B C D), reviewer, decided
  work/raw/check/<school>.csv   every problem found (nothing in the final table may be released while any remains)
  work/raw/check/summary.json   per school: decided / undecided, hidden known-answer accuracy, audit result
Checks
  undecided            a review item has no decision
  catch_missed         the reviewer's label (or cut, IoU < 0.5) differs from a hidden known answer; the reviewer's
                       other decisions within 30 minutes are listed for a second look
  audit_disagrees      the reviewer disagrees with what the automatic rules would have accepted: the automatic
                       path made an error; all automatic items of that school must be re-checked
  stale_decision       the decision was made on items whose window no longer contains its cut, or on another version
                       of the original
  source_changed       an original changed since it was probed
  signer_not_confirmed the file's signer is not confirmed any more
  duplicate_gloss      a signer has a gloss twice
  overlap              two accepted cuts share frames of one original
  not_signer / several reviewer said the file is not this signer / the cut holds several signs: still to resolve
"""
import collections, csv, json, os, sys, datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import raw_common as rc
from raw_verdict import iou

DEC = os.environ.get('RAW_DECISIONS', f'{rc.H}/review/raw_decisions.csv')


def tparse(s):
    try:
        return datetime.datetime.strptime(s, '%Y-%m-%d %H:%M:%S')
    except Exception:
        return None


if __name__ == '__main__':
    schools = sys.argv[1:]
    L = rc.load_ledger()
    dec = {}
    if os.path.exists(DEC):
        for r in csv.DictReader(open(DEC, encoding='utf-8')):
            dec[r['slot']] = r
    alldec = sorted(dec.values(), key=lambda r: r['time'])
    catch = {c['id']: c for c in json.load(open(f'{rc.W}/review_catch.json'))['catch']} if os.path.exists(f'{rc.W}/review_catch.json') else {}
    items = {it['id']: it for it in json.load(open(f'{rc.W}/review_items.json', encoding='utf-8'))['items']} if os.path.exists(f'{rc.W}/review_items.json') else {}
    summary = json.load(open(f'{rc.W}/check/summary.json')) if os.path.exists(f'{rc.W}/check/summary.json') else {}
    for school in schools:
        V = list(csv.DictReader(open(f'{rc.W}/verdict/{school}.csv', encoding='utf-8')))
        sg = {r['rid']: r for r in csv.DictReader(open(f'{rc.W}/signer/{school}.csv', encoding='utf-8'))}
        final, issues = [], []
        iss = lambda slot, kind, detail: issues.append(dict(slot=slot, issue=kind, detail=detail))
        n_catch = n_catch_ok = n_audit = n_audit_bad = 0
        for v in V:
            slot, rid = v['slot'], v['rid']
            try:
                rc.check_source(rid, L)
            except SystemExit as e:
                iss(slot, 'source_changed', str(e)); continue
            s = sg.get(rid, {})
            who = s.get('signer') if s.get('status') == 'confirmed' else ''
            d = dec.get(slot)
            if slot in catch:
                k = catch[slot]
                if not d:
                    iss(slot, 'undecided', 'hidden known-answer item'); continue
                n_catch += 1
                ok = d['choice'] == k['label'] and d['start_f'] != '' and iou(int(d['start_f']), int(d['end_f']) + 1,
                                                                             int(k['start_f']), int(k['end_f']) + 1) >= 0.5
                n_catch_ok += ok
                if not ok:
                    t = tparse(d['time'])
                    near = [x['slot'] for x in alldec if x['reviewer'] == d['reviewer'] and t and tparse(x['time'])
                            and abs((tparse(x['time']) - t).total_seconds()) <= 1800 and x['slot'] != slot]
                    iss(slot, 'catch_missed', f"reviewer {d['reviewer']} chose {d['choice']} {d['start_f']}-{d['end_f']}, "
                        f"known {k['label']} {k['start_f']}-{k['end_f']}; second look at {len(near)} decisions: {' '.join(near[:50])}")
            if v['verdict'] in ('keep', 'new') and slot not in catch:
                if not who:
                    iss(slot, 'signer_not_confirmed', s.get('status', 'unknown')); continue
                keep = v['verdict'] == 'keep'          # keep the existing clip's own (hand-made) cut
                final.append(dict(name='', rid=rid, start_f=v['d_start_f'] if keep else v['start_f'],
                                  end_f=v['d_end_f'] if keep else v['end_f'], fps=v['fps'], signer=who, cat=v['cat'],
                                  gid=v['gid'], how=v['verdict'], existing_clip=v['d_clip'],
                                  evidence=f"A={v['gid']}({v['kind']}) B={v['b']} C=#{v['c_rank']} D={v['d_label'] or '-'}",
                                  reviewer='', decided=''))
                continue
            if v['verdict'] != 'review' and slot not in catch:
                continue
            if not d:
                iss(slot, 'undecided', v['reasons'][:200]); continue
            it = items.get(slot)
            if d['sig'] != f"{L[rid]['size']}:{L[rid]['mtime']}":
                iss(slot, 'stale_decision', 'made on another version of the original'); continue
            if d['start_f'] != '' and it and not (it['a0'] <= int(d['start_f']) <= int(d['end_f']) < it['b0']):
                iss(slot, 'stale_decision', 'the cut is outside the current window'); continue
            if v['audit'] == '1':
                n_audit += 1
                auto = v['d_label'] if v['d_clip'] else v['gid']
                if d['choice'] != auto:
                    n_audit_bad += 1
                    iss(slot, 'audit_disagrees', f"automatic rules would have accepted {auto}; reviewer chose {d['choice']}")
            ch = d['choice']
            if ch in ('not_signer', 'several', 'unsure'):
                iss(slot, ch, d['note'][:200]); continue
            if ch in ('junk', 'wrong_sign'):
                continue
            if not who:
                iss(slot, 'signer_not_confirmed', s.get('status', 'unknown')); continue
            final.append(dict(name='', rid=rid, start_f=d['start_f'], end_f=d['end_f'], fps=v['fps'], signer=who, cat=v['cat'],
                              gid=ch, how='reviewed', existing_clip=v['d_clip'] if v['d_label'] == ch else '',
                              evidence=f"A={v['gid']}({v['kind']}) B={v['b']} C=#{v['c_rank']} D={v['d_label'] or '-'}",
                              reviewer=d['reviewer'], decided=d['time']))
        if n_audit_bad:
            iss('', 'audit_disagrees', f'{n_audit_bad} of {n_audit} audit items differ: re-check every automatic item of {school}')
        # duplicates and overlaps
        by = collections.defaultdict(list)
        for f in final:
            by[(f['signer'], f['cat'], f['gid'])].append(f)
        for k, fs in by.items():
            if len(fs) > 1:
                for f in fs:
                    iss(f"{f['rid']}@{f['start_f']}", 'duplicate_gloss', f'signer {k[0]} has {k[2]} {len(fs)} times')
            for j, f in enumerate(sorted(fs, key=lambda f: (f['rid'], int(f['start_f'])))):
                f['name'] = f"{k[0]}_{k[1]}_{k[2]}" + (f'_{j}' if j else '')
        byr = collections.defaultdict(list)
        for f in final:
            byr[f['rid']].append(f)
        for rid, fs in byr.items():
            fs.sort(key=lambda f: int(f['start_f']))
            for a, b in zip(fs, fs[1:]):
                if int(b['start_f']) <= int(a['end_f']):
                    iss(f"{rid}@{a['start_f']}", 'overlap', f"{a['name']} and {b['name']} share frames")
            n = int(L[rid]['nb_frames'] or 0)
            for f in fs:
                if n and not (0 <= int(f['start_f']) <= int(f['end_f']) < n):
                    iss(f"{rid}@{f['start_f']}", 'outside_file', f"{f['name']} {f['start_f']}-{f['end_f']} vs {n} frames")
        final.sort(key=lambda f: f['name'])
        rc.write_csv(f'{rc.W}/final/{school}.csv', final, ['name', 'rid', 'start_f', 'end_f', 'fps', 'signer', 'cat', 'gid', 'how',
                                                          'existing_clip', 'evidence', 'reviewer', 'decided'])
        rc.write_csv(f'{rc.W}/check/{school}.csv', issues, ['slot', 'issue', 'detail'])
        c = collections.Counter(i['issue'] for i in issues)
        summary[school] = dict(final=len(final), how=dict(collections.Counter(f['how'] for f in final)), issues=dict(c),
                               catch=f'{n_catch_ok}/{n_catch}', audit=f'{n_audit - n_audit_bad}/{n_audit} agree',
                               releasable=not issues)
        rc.log(f'{school}: {len(final)} signs in the final table; issues {dict(c)}; hidden known answers {n_catch_ok}/{n_catch}; '
               f'audit {n_audit - n_audit_bad}/{n_audit}')
    os.makedirs(f'{rc.W}/check', exist_ok=True)
    json.dump(summary, open(f'{rc.W}/check/summary.json', 'w'), indent=1)
