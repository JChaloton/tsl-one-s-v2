"""Alarm test: inject known faults into a copy of a processed school and check that each one is caught.

usage: raw_selftest.py SCHOOL [--keep] [--only test1,test2]
Needs the school processed up to the verdict (raw_words, raw_place, raw_signer, raw_slots, raw_verdict).
Each test copies work/raw to a temporary folder (RAW_WORK), injects one fault, re-runs the affected steps there
and checks the result. The real work/raw is never touched. Pass rule for every label fault: no slot of the faulty
file is accepted automatically with a wrong label ("silent wrong" = 0).
For the test the school's gate is forced open and every file's proposed signer is confirmed (decisions file) (so that the automatic path is
actually exercised; otherwise everything would go to review and the test would prove nothing).

Tests
  1 spoken_shift      the words of one file all shifted to the next gloss of the list
  2 wrong_category    one file moved to another category folder
  3 wrong_signer      one file given to another signer
  4 existing_shift    the existing clips of one file relabelled by one (a positional shift)
  5 truncated_pose    the pose of one file cut short (a broken read)
  6 source_changed    an original's size differs from the ledger
  7 name_collision    two files with one name in two categories get different keys
  8 similar_word      one word replaced by another gloss of the category, heard clearly
  9 duplicate         the same recording in two folders: only one copy is used
 10 e_swapped         an E: camera file paired with the wrong G: original fails the duration, picture or sound check
 11 sync_same_camera  no two files of one camera are paired as recorded at the same moment; no pair scores above 1;
                      every pair agrees with its camera clocks (within CLOCK_TOL of the skew of those two cameras)
 12 missed_announce   whole announcements removed (no voice at all) between two heard words N-1 and N+1: the slot
                      of N-1 must not take sign N, no slot may get gloss N by position, and sign N must get a slot of
                      its own (unheard, unlabelled) in at least MISSED_CATCH of the cases
 13 regional_order    Provinces announced in the regional order, as at Chonburi and Setsatian (recording_order.py):
                      with no order assumed every clear word gets its own gloss and nothing is guessed from
                      neighbours; the gloss-ID-order alignment must not be used there (it drops words)
Output work/raw/selftest/<school>.json and a table on screen. Exit code 1 if any test fails.
"""
import collections, copy, csv, json, os, shutil, subprocess, sys, tempfile, zlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import raw_common as rc

PY = sys.executable
HERE = os.path.dirname(os.path.abspath(__file__))


def rd(p):
    return list(csv.DictReader(open(p, encoding='utf-8')))


def mount_hint(out):
    """a hint when a step failed because a Windows drive (Google Drive G:) is not mounted or went stale in WSL."""
    if '/mnt/' not in out or not any(k in out for k in ('No such file', 'No such device')):
        return ''
    mnt = out.split('/mnt/', 1)[1].split('/')[0]
    try:
        empty = not os.listdir(f'/mnt/{mnt}')
    except OSError:
        empty = True
    return (f'\n-> /mnt/{mnt} is empty or disconnected: the drive is not mounted in WSL (after a WSL restart, or Google '
            f'Drive restarted in Windows). Run: mount-g' if empty else '')


MADE = []          # temp copies made by setup(), removed at the end unless --keep


class StepFailed(Exception):
    pass


def run(step, school, env, *extra, check=True):
    """run one pipeline step in the test copy. check=True: a failing step fails the test. Otherwise the test would
    read the unchanged output of the step before and pass without testing anything (2026-12-08: Google Drive went
    stale mid-run, raw_slots crashed, and similar_word 'passed' on the old slots)."""
    r = subprocess.run([PY, f'{HERE}/{step}.py', school, *extra], env=env, capture_output=True, text=True)
    out = (r.stdout + r.stderr)[-2000:]
    if check and r.returncode:
        last = out.strip().splitlines()[-1] if out.strip() else ''
        raise StepFailed(f'{step} exit {r.returncode}: {last}{mount_hint(out)}')
    return r.returncode, out


def setup(school):
    tmp = tempfile.mkdtemp(prefix='raw_selftest_')
    MADE.append(tmp)
    shutil.copytree(rc.W, f'{tmp}/raw', ignore=shutil.ignore_patterns('selftest', 'probe_cache.jsonl'))
    env = dict(os.environ, RAW_WORK=f'{tmp}/raw', RAW_POSE=rc.POSE)
    json.dump(dict(school=school, passed=True, why='forced open by the alarm test'), open(f'{tmp}/raw/gate/{school}.json', 'w'))
    # every file's proposed signer is confirmed through the decisions file, as the author would do in the page
    S = rd(f'{tmp}/raw/signer/{school}.csv')
    dec = [dict(time='2000-01-01 00:00:00', reviewer='selftest', group=r['rid'], signer=r['proposed'] or '99', note='selftest')
           for r in S if r['status'] != 'confirmed']
    old = rd(f'{tmp}/raw/signer_decisions.csv') if os.path.exists(f'{tmp}/raw/signer_decisions.csv') else []
    rc.write_csv(f'{tmp}/raw/signer_decisions.csv', old + dec, ['time', 'reviewer', 'group', 'signer', 'note'])
    # the baseline must run cleanly: if it crashes, every test would read the old (gate-closed) verdict and
    # report 'nothing to test' instead of the real error (2026-12-08: Google Drive not mounted in WSL after a restart)
    for step in ('raw_signer', 'raw_verdict'):
        code, out = run(step, school, env, check=False)
        if code:
            shutil.rmtree(tmp, ignore_errors=True)
            raise SystemExit(f'{step} failed before any test could start (exit {code}):\n{out[-800:]}{mount_hint(out)}')
    return tmp, env


def auto_rows(tmp, school, rid=None):
    return [v for v in rd(f'{tmp}/raw/verdict/{school}.csv') if v['verdict'] in ('keep', 'new') and (rid is None or v['rid'] == rid)]


def by_file(rows):
    d = collections.defaultdict(list)
    for v in rows:
        d[v['rid']].append(v)
    return d


def truth_by_footage(base, v):
    """the true label of the footage an automatic slot covers after the fault: the baseline slot of the same file
    that overlaps it most (IoU >= 0.5), and that slot's confirmed existing clip label or else its spoken word.
    '' when no baseline slot covers it (then the slot counts as wrong). Not by slot name: after a fault the cutter
    may give a slot name other footage (2026-12-08: similar_word, slot #2 moved to the footage of sign 0316 and was
    labelled 0316, which is right, but the name-based truth said 0314)."""
    if v['start_f'] == '' or v['end_f'] == '':
        return ''
    a0, a1 = float(v['start_f']), float(v['end_f'])
    best, lab = 0.0, ''
    for b in base.get(v['rid'], []):
        if b['start_f'] == '' or b['end_f'] == '':
            continue
        b0, b1 = float(b['start_f']), float(b['end_f'])
        uni = max(a1, b1) - min(a0, b0)
        iou = max(0.0, min(a1, b1) - max(a0, b0)) / uni if uni > 0 else 0.0
        if iou > best:
            best, lab = iou, (b['d_label'] or b['gid'])
    return lab if best >= 0.5 else ''


def pick_file(tmp, school):
    """a file with many automatic slots and placed clips (so every source is exercised)."""
    V = rd(f'{tmp}/raw/verdict/{school}.csv')
    c = collections.Counter(v['rid'] for v in V if v['verdict'] in ('keep', 'new'))
    if not c:
        raise SystemExit('no automatic slots in this school even with the gate open: nothing to test')
    return c.most_common(1)[0][0]


def nxt(gl, g, k=1):
    ids = [x['gid'] for x in gl]
    return ids[(ids.index(g) + k) % len(ids)] if g in ids else g


def glists():
    by = collections.defaultdict(list)
    for g in rd(f'{rc.H}/work/gloss_thai.csv'):
        by[g['category']].append(g)
    return by


def t_spoken_shift(school):
    tmp, env = setup(school)
    run('raw_verdict', school, env)
    rid = pick_file(tmp, school)
    base = by_file(rd(f'{tmp}/raw/verdict/{school}.csv'))
    G = glists()
    W = rd(f'{tmp}/raw/words/{school}.csv')
    for w in W:
        if w['rid'] == rid and w['gid']:
            w['gid'] = nxt(G[w['cat']], w['gid']); w['kind'] = 'word'; w['sim'] = '1.0'; w['ambiguous'] = '0'
    rc.write_csv(f'{tmp}/raw/words/{school}.csv', W)
    run('raw_slots', school, env); run('raw_verdict', school, env)
    bad = [v['slot'] for v in auto_rows(tmp, school, rid) if v['gid'] != truth_by_footage(base, v)]
    return tmp, not bad, f'{rid}: {len(bad)} wrong labels accepted automatically ' + ' '.join(bad[:5])


def t_wrong_category(school):
    tmp, env = setup(school)
    L = rd(f'{tmp}/raw/ledger.csv')
    files = rd(f'{tmp}/raw/words/{school}_files.csv')
    rid = max(files, key=lambda f: int(f['n_word']))['rid']
    other = next(c for c in sorted({r['cat'] for r in L if r['cat']}) if c != next(r for r in L if r['rid'] == rid)['cat'])
    for r in L:
        if r['rid'] == rid:
            r['cat'] = other
    rc.write_csv(f'{tmp}/raw/ledger.csv', L)
    code, out = run('raw_words', school, env, check=False)
    f = next(x for x in rd(f'{tmp}/raw/words/{school}_files.csv') if x['rid'] == rid)
    run('raw_slots', school, env); run('raw_verdict', school, env)
    auto = auto_rows(tmp, school, rid)
    ok = f['flag'] == 'wrong_category?' and not auto
    return tmp, ok, f"{rid} put in category {other}: file flag '{f['flag']}', {len(auto)} automatic slots"


def t_wrong_signer(school):
    tmp, env = setup(school)
    run('raw_verdict', school, env)
    P = rd(f'{tmp}/raw/place/{school}.csv')
    placed = collections.Counter(p['rid'] for p in P if p['clear'] == '1')
    rid = placed.most_common(1)[0][0]
    S = rd(f'{tmp}/raw/signer/{school}.csv')
    real = next(r for r in S if r['rid'] == rid)['signer']
    others = sorted({r['signer'] for r in S if r['signer'] not in (real, '', 'none', '99')}) or ['98']
    dec = f'{tmp}/raw/signer_decisions.csv'
    D = [d for d in rd(dec) if d['group'] != rid]
    D.append(dict(time='2000-01-01 00:00:01', reviewer='selftest', group=rid, signer=others[0], note='injected'))
    rc.write_csv(dec, D, ['time', 'reviewer', 'group', 'signer', 'note'])
    run('raw_signer', school, env); run('raw_verdict', school, env)
    st = next(r for r in rd(f'{tmp}/raw/signer/{school}.csv') if r['rid'] == rid)
    auto = auto_rows(tmp, school, rid)
    return tmp, st['status'] == 'conflict' and not auto, f"{rid} (signer {real}) given {others[0]}: status {st['status']}, {len(auto)} automatic slots"


def t_existing_shift(school):
    tmp, env = setup(school)
    run('raw_verdict', school, env)
    G = glists()
    P = rd(f'{tmp}/raw/place/{school}.csv')
    rid = collections.Counter(p['rid'] for p in P if p['clear'] == '1' and p['label_status'] == 'confirmed').most_common(1)[0][0]
    for p in P:
        if p['rid'] == rid and p['label']:
            p['label'] = nxt(G[p['cat']], p['label'])
    rc.write_csv(f'{tmp}/raw/place/{school}.csv', P)
    run('raw_verdict', school, env)
    V = [v for v in rd(f'{tmp}/raw/verdict/{school}.csv') if v['rid'] == rid]
    keep = [v for v in V if v['verdict'] == 'keep']
    grouped = sum('possible numbering shift' in v['reasons'] for v in V)
    return tmp, not keep, f'{rid}: {len(keep)} kept despite the shifted labels; {grouped} marked as a possible shift'


def t_truncated_pose(school):
    tmp, env = setup(school)
    run('raw_verdict', school, env)
    rid = pick_file(tmp, school)
    pose = f'{tmp}/pose'
    for dp, dn, fn in os.walk(rc.POSE):
        for f in fn:
            src = os.path.join(dp, f); dst = os.path.join(pose, os.path.relpath(src, rc.POSE))
            os.makedirs(os.path.dirname(dst), exist_ok=True); os.symlink(src, dst)
    p = os.path.join(pose, rid + '.npz')
    z = dict(np.load(p)); n = int(z['n_frames']) // 2
    for k in ('pose', 'lh', 'rh'):
        z[k] = z[k][:n]
    z['n_frames'] = n
    os.remove(p); np.savez_compressed(p, **z)
    m = json.load(open(p + '.json')); m['n_frames'] = n; m['frames_ok'] = int(abs(n - m['header_frames']) <= 1)
    os.remove(p + '.json'); json.dump(m, open(p + '.json', 'w'))
    env['RAW_POSE'] = pose
    run('raw_slots', school, env); run('raw_verdict', school, env)
    auto = auto_rows(tmp, school, rid)
    return tmp, not auto, f'{rid} pose cut to {n} frames: {len(auto)} automatic slots'


def t_source_changed(school):
    tmp, env = setup(school)
    L = rd(f'{tmp}/raw/ledger.csv')
    rid = rd(f'{tmp}/raw/slots/{school}.csv')[0]['rid']        # a file this run actually uses
    for r in L:
        if r['rid'] == rid:
            r['size'] = str(int(r['size']) + 1)
    rc.write_csv(f'{tmp}/raw/ledger.csv', L)
    code, out = run('raw_slots', school, env, check=False)
    return tmp, code != 0 and 'changed since it was probed' in out, f'raw_slots exit {code}: {out.strip().splitlines()[-1] if out.strip() else ""}'


def t_name_collision(school):
    a, b = f'{school}/1_Country/IMG_0030.MOV', f'{school}/2_Continents/IMG_0030.MOV'
    ok = rc.pose_path(a) != rc.pose_path(b)
    from raw_asr import out_path, wav_path
    ok = ok and out_path(a) != out_path(b) and wav_path(a) != wav_path(b)
    return None, ok, 'pose, transcript and audio paths differ for one file name in two categories'


def t_similar_word(school):
    tmp, env = setup(school)
    run('raw_verdict', school, env)
    V = rd(f'{tmp}/raw/verdict/{school}.csv')
    base = by_file(V)
    G = glists()
    W = rd(f'{tmp}/raw/words/{school}.csv')
    changed = []
    auto = {v['slot'] for v in V if v['verdict'] in ('keep', 'new')}
    # every heard word of an automatic slot (these are the ones a misheard word could slip through), plus every 5th
    # other heard word, becomes the gloss two places later; chosen by crc32, so the test is the same on every run
    for w in W:
        sl_ = f"{w['rid']}#{w['seg']}"
        if w['kind'] == 'word' and w['gid'] and len(changed) < 60 and (sl_ in auto or zlib.crc32((w['rid'] + w['start']).encode()) % 5 == 0):
            w['gid'] = nxt(G[w['cat']], w['gid'], 2); w['sim'] = '1.0'; w['ambiguous'] = '0'
            changed.append(f"{w['rid']}#{w['seg']}")
    rc.write_csv(f'{tmp}/raw/words/{school}.csv', W)
    run('raw_slots', school, env); run('raw_verdict', school, env)
    files = {c.split('#')[0] for c in changed}
    bad = [v['slot'] for v in auto_rows(tmp, school) if v['rid'] in files and v['gid'] != truth_by_footage(base, v)]
    return tmp, not bad, f'{len(changed)} words replaced: {len(bad)} accepted automatically with the wrong gloss ' + ' '.join(bad[:5])


def t_duplicate(school):
    from raw_probe import mark_duplicates
    base = dict(school=school, folder='1_Country', file='A.MP4', qhash='x', duration='10.0', dup_group='', _iss=[])
    rows = [dict(base, rid=f'{school}/1_Country/A.MP4'), dict(base, rid=f'{school}/2_Continents/A.MP4', folder='2_Continents'),
            dict(base, rid=f'Old/1_Country/A.MP4', _iss=[('excluded_folder', '')]), dict(base, rid=f'{school}/1_Country/B.MP4', qhash='y', _iss=[])]
    for r in rows:
        r['_iss'] = list(r['_iss'])
    mark_duplicates(rows)
    dup = [r['rid'] for r in rows if any(i[0] == 'duplicate' for i in r['_iss'])]
    ok = sorted(dup) == sorted([rows[1]['rid'], rows[2]['rid']])
    return None, ok, f'marked duplicate: {dup}'


def t_e_swapped(school):
    """an E: file matched to the wrong G: original must fail the duration or picture check."""
    import raw_source as rs
    L = {r['rid']: r for r in rd(f'{rc.W}/ledger.csv')}
    M = [m for m in rd(f'{rc.W}/e_map.csv') if m['status'] == 'verified' and L.get(m['rid'], {}).get('school') == school]
    if len(M) < 10:
        return None, False, 'fewer than 10 verified E: files in this school'
    M.sort(key=lambda m: float(m['e_duration']))
    bad = []
    for i in range(0, len(M) - 1, max(1, len(M) // 8)):   # neighbours by duration: the hardest swaps for the check
        g = dict(L[M[i]['rid']]); e = dict(M[i + 1]); e['e_duration'] = float(e['e_duration'])
        g['duration'] = L[M[i]['rid']]['g_duration']          # the G: copy's own duration
        v = rs.verify((g, e))
        if v['status'] == 'verified':
            bad.append(f"{M[i]['rid']} <- {e['e_path']}")
    return None, not bad, f'{len(bad)} wrong E:/G: pairs passed verification ' + ' '.join(bad[:3])


def t_sync_same_camera(school):
    """two files of one camera series and date must never be paired as recorded at the same moment."""
    from raw_signer import group_of
    L = {r['rid']: r for r in rd(f'{rc.W}/ledger.csv')}
    P = rd(f'{rc.W}/sync/{school}.csv') if os.path.exists(f'{rc.W}/sync/{school}.csv') else []
    bad = [f"{p['rid_a']} ~ {p['rid_b']}" for p in P if group_of(L[p['rid_a']])[0] == group_of(L[p['rid_b']])[0]
           and group_of(L[p['rid_a']])[0].split('|')[1] != 'nocam']
    over = [p for p in P if float(p['peak']) > 1.0001]
    from raw_sync import CLOCK_TOL
    clk = [p for p in P if not p.get('clock_skew') or abs(float(p['skew']) - float(p['clock_skew'])) > CLOCK_TOL + 0.05]
    noE = [p for p in P if L[p['rid_a']].get('src') != 'E' or L[p['rid_b']].get('src') != 'E']
    ok = not bad and not over and not clk and not noE and bool(P)
    return None, ok, (f'{len(P)} pairs; {len(bad)} within one camera; {len(over)} with a score above 1; '
                      f'{len(clk)} off the camera clocks; {len(noE)} without a camera clock ') + ' '.join(bad[:2])


MISSED_N, MISSED_CATCH = 40, 0.8


def t_missed_announce(school):
    from raw_verdict import iou
    tmp, env = setup(school)
    S = rd(f'{tmp}/raw/slots/{school}.csv')
    by = collections.defaultdict(list)
    for s in S:
        by[s['rid']].append(s)
    cases = []                                    # (rid, slot N-1, slot N): three heard words in gloss order, all cut
    for rid, ss in sorted(by.items(), key=lambda kv: zlib.crc32(kv[0].encode())):
        ss = sorted([s for s in ss if '+' not in s['slot']], key=lambda s: float(s['word_start']))
        for a, b, c in zip(ss, ss[1:], ss[2:]):
            try:
                ok = int(b['gid']) == int(a['gid']) + 1 and int(c['gid']) == int(b['gid']) + 1
            except ValueError:
                ok = False
            if ok and all(x['kind'] == 'word' and x['start_f'] != '' and not x['flags'] for x in (a, b, c)):
                cases.append((rid, a, b)); break
        if len(cases) >= MISSED_N:
            break
    if len(cases) < 10:
        return tmp, False, f'only {len(cases)} usable cases (need 10)'
    gone = {(rid, b['seg']) for rid, a, b in cases}
    W = [w for w in rd(f'{tmp}/raw/words/{school}.csv') if (w['rid'], w['seg']) not in gone]
    rc.write_csv(f'{tmp}/raw/words/{school}.csv', W)
    run('raw_slots', school, env); run('raw_verdict', school, env)
    S2 = collections.defaultdict(list)
    for s in rd(f'{tmp}/raw/slots/{school}.csv'):
        S2[s['rid']].append(s)
    V = {v['slot']: v for v in rd(f'{tmp}/raw/verdict/{school}.csv')}
    took, guessed, caught, silent = [], [], 0, []
    for rid, a, b in cases:
        sign_n = (int(b['start_f']), int(b['end_f']) + 1)
        for s in S2[rid]:
            if s['start_f'] == '':
                continue
            o = iou(int(s['start_f']), int(s['end_f']) + 1, *sign_n)
            if s['gid'] == b['gid']:
                guessed.append(s['slot'])
            if s['slot'] == a['slot'] and o >= 0.5:
                took.append(s['slot'])
                if V.get(s['slot'], {}).get('verdict') in ('keep', 'new'):
                    silent.append(s['slot'])
            if s['gid'] == '' and s['slot'].startswith(a['slot'] + '+') and o >= 0.5:
                caught += 1
    share = caught / len(cases)
    ok = not silent and not guessed and share >= MISSED_CATCH
    return tmp, ok, (f'{len(cases)} announcements removed: sign N got its own unlabelled slot in {share:.0%} '
                     f'(need {MISSED_CATCH:.0%}); slot N-1 took sign N {len(took)}x ({len(silent)} automatic); '
                     f'gloss N given by position {len(guessed)}x ') + ' '.join((silent + guessed)[:3])


def t_regional_order(school):
    """synthetic: a file announcing 8 provinces in the regional script, each word heard clearly, one announcement silent."""
    import recording_order, raw_words as rw
    G = rw.gloss_lists()['19']
    by = {g['gid']: g for g in G}
    script = ['0668', '0691', '0696', '0685', '0698', '0732', '0739', '0677']      # Bangkok, Nonthaburi, ... Chai Nat
    toks, sp = [], []
    for i, gid in enumerate(script):
        t0 = 5.0 * i
        sp.append([t0, t0 + 1.0])
        if i != 4:                                                   # Prachinburi silent: must stay unlabelled
            toks.append(dict(text=by[gid]['thai'] + 'ครับ', start=t0 + 0.1, end=t0 + 0.9, flags=[]))
    d = dict(file='synthetic.mp4', tokens=toks, speech=sp)
    R = rw.match_file(d, G, ordered=False)
    got = {round(float(r['start'])): r for r in R if r['kind'] != 'junk'}
    wrong = [f"{script[i]}->{got.get(5 * i, {}).get('gid', '?')}" for i in range(len(script)) if i != 4
             and got.get(5 * i, {}).get('gid') != script[i]]
    guessed = [r['gid'] for r in R if r['kind'] == 'inferred']
    A = rw.match_file(d, G, ordered=True)
    dropped = sum(1 for i in range(len(script)) if i != 4 and not any(round(float(r['start'])) == 5 * i and r['gid'] == script[i]
                                                                    and r['kind'] == 'word' for r in A))
    cfg = (not recording_order.ordered('13.01.2025_Sot_Chon_720p', '19') and not recording_order.ordered('15.01.2025_Setsatian', 19)
           and recording_order.ordered('13.01.2025_Sot_Chon_720p', '17') and recording_order.ordered('10022025_Sot_Prachinburi_720p', '19'))
    ok = not wrong and not guessed and cfg and dropped > 0
    return None, ok, (f'no order: {len(script) - 1 - len(wrong)}/{len(script) - 1} words right, {len(guessed)} guessed from neighbours; '
                      f'gloss-ID order would lose {dropped}; config {"ok" if cfg else "WRONG"} ') + ' '.join(wrong[:3])


TESTS = [t_spoken_shift, t_wrong_category, t_wrong_signer, t_existing_shift, t_truncated_pose, t_source_changed,
         t_name_collision, t_similar_word, t_duplicate, t_e_swapped, t_sync_same_camera,
         t_missed_announce, t_regional_order]

if __name__ == '__main__':
    school = sys.argv[1]; keep = '--keep' in sys.argv
    only = sys.argv[sys.argv.index('--only') + 1].split(',') if '--only' in sys.argv else []
    res = []
    for t in [t for t in TESTS if not only or t.__name__[2:] in only]:
        try:
            tmp, ok, detail = t(school)
        except Exception as e:
            tmp, ok, detail = None, False, f'test could not run: {type(e).__name__}: {e}'
        res.append(dict(test=t.__name__[2:], passed=bool(ok), detail=detail))
        rc.log(f"{'PASS' if ok else 'FAIL'}  {t.__name__[2:]:16s} {detail}")
        if not keep:
            for d in MADE:
                shutil.rmtree(d, ignore_errors=True)
            MADE.clear()
    os.makedirs(f'{rc.W}/selftest', exist_ok=True)
    out = f'{rc.W}/selftest/{school}.json'
    if only and os.path.exists(out):                 # a partial run updates only its tests
        old = {r['test']: r for r in json.load(open(out))}
        old.update({r['test']: r for r in res}); res = list(old.values())
    json.dump(res, open(out, 'w'), indent=1)
    sys.exit(0 if all(r['passed'] for r in res) else 1)
