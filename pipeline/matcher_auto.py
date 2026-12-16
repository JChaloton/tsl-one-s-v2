"""The learned pose matcher keeps learning from confirmed labels, and replaces the current one only after passing
every gate. No confirmation needed; you see one line in the Exit dialog.

usage: matcher_auto.py maybe [--force]   start a learning cycle if one is due (after_review.py runs this in the
                                         background after every passing update)
       matcher_auto.py status            current model, last cycle, labels learned since
       matcher_auto.py check             quick: the promoted model's files load and give the saved fingerprints
                                         (check_all.py runs this)
       matcher_auto.py rollback [RUN]    go back to an earlier promoted model, or to DTW ('dtw')

When a cycle is due (all must hold):
  - at least NEW_LABELS confirmed labels (matcher_common.TRAIN_OK; never 'spoken') changed since the model in use
    was trained, or WEEK_DAYS days since it and any change at all; a cycle that failed waits for another
    NEW_LABELS changes (no retry loop); no model yet = due as soon as features exist
  - no cutting job (raw_*.py), no after-review update and no other cycle running; at least START_FREE_MB free memory
A cycle (work/matcher/auto.log), stopping at the first failure; nothing changes until the very end:
  1 features for new clips (matcher_features.py)
  2 the current DTW matcher measured on today's answers (matcher_eval.py baseline)
  3 candidate measured on signers it never saw (matcher_train.py cv, 5 folds)
  4 alarm test: the same training with shuffled labels (1 fold) must come out far worse; otherwise the
    measurement could not catch a broken model and nothing is promoted
  5 the candidate trained on everyone (matcher_train.py final; its numpy copy must equal PyTorch)
  6 gates (all must pass):
      beats DTW        top-1 >= DTW + 0.02 and top-3 >= DTW
      no group hurt    no signer group's top-3 more than 0.03 below DTW's on that group
      not worse        if a learned model is in use: top-1 and top-3 >= its own numbers - 0.01
      alarm caught     on the shuffled run's fold(s): shuffled top-1 <= label-free level + 0.10 (label-free = the
                       better of DTW and raw features) AND the candidate's top-1 >= shuffled + 0.15. A leak would let
                       the shuffled model score near the real one. (The old rule, <= half of DTW, can never pass: the
                       features alone score ~50%; investigated and changed with the author, 2026-12-08.)
      downstream       check_all.py --full passes with the candidate (set only for that run, never for other jobs)
  7 promote: work/matcher/current.json points to the new run; history/matcher.jsonl (in git) gets a line and is
    committed. The old model stays on disk for rollback.
"""
import argparse, json, os, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matcher_common as mc

H = mc.H
PL = f'{H}/pipeline'
PY = os.path.expanduser('~/miniconda3/envs/video_trim_gpu/bin/python')        # pipeline (numpy) env
PYT = os.path.expanduser('~/miniconda3/envs/spoter_python310/bin/python')      # PyTorch + CUDA env
CUR = f'{mc.OUT}/current.json'
STATUS = f'{mc.OUT}/status.json'
LOCK = f'{mc.OUT}/auto.lock'
LOG = f'{mc.OUT}/auto.log'
HIST = f'{H}/history/matcher.jsonl'
NEW_LABELS, WEEK_DAYS, START_FREE_MB = 500, 7, 3000
G_BEAT, G_GROUP, G_DRIFT = 0.02, 0.03, 0.01
G_ALARM_ABOVE, G_ALARM_GAP = 0.10, 0.15


def log(m):
    line = f'{time.strftime("%Y-%m-%d %H:%M:%S")} {m}'
    print(line, flush=True)
    with open(LOG, 'a') as fh:
        fh.write(line + '\n')


def jload(p, default=None):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return default


def jsave(p, d):
    tmp = p + '.tmp'; json.dump(d, open(tmp, 'w'), indent=1); os.replace(tmp, p)


def read_status():
    """status.json, with a 'running' cycle whose process is gone shown as 'interrupted' (and saved so)."""
    st = jload(STATUS, {})
    if st.get('state') == 'running':
        pid = str(st.get('pid', ''))
        if not (pid.isdigit() and os.path.exists(f'/proc/{pid}')):
            st = dict(state='interrupted', ended=time.strftime('%Y-%m-%d %H:%M:%S'), step=st.get('step'),
                      started=st.get('started'), why='the learning process stopped before finishing (machine or '
                      'session ended); nothing was promoted, the matcher in use is unchanged; it will try again')
            jsave(STATUS, st)
            if os.path.exists(LOCK):
                os.remove(LOCK)
    return st


def train_labels():
    L = mc.labels()
    return {c: g for c, (s, cat, g, d) in L.items() if d in mc.TRAIN_OK and g}


def changes_since(ref):
    """number of confirmed labels that differ from the training labels of ref (a dict clip -> gid)."""
    now = train_labels()
    return sum(1 for c, g in now.items() if ref.get(c) != g) + sum(1 for c in ref if c not in now)


def last_trained():
    cur = jload(CUR)
    if cur:
        return cur, jload(f'{mc.OUT}/runs/{cur["run"]}/train_labels.json', {})
    return None, {}


def busy():
    import job_watch
    j = job_watch.jobs()
    if j:
        return f'cutting job running ({j[0]["script"]} pid {j[0]["pid"]})'
    lock = f'{H}/work/after_review.lock'
    if os.path.exists(lock):
        pid = open(lock).read().strip()
        if pid.isdigit() and os.path.exists(f'/proc/{pid}'):
            return 'after-review update running'
    if os.path.exists(LOCK):
        pid = open(LOCK).read().strip()
        if pid.isdigit() and os.path.exists(f'/proc/{pid}'):
            return f'another learning cycle running (pid {pid})'
    if not mc.mem_ok(START_FREE_MB):
        return f'only {mc.mem_free_mb()} MB free memory (need {START_FREE_MB})'
    return ''


def due():
    if not os.path.exists(mc.FEATS):
        return 'no features yet (matcher_features.py)'
    cur, ref = last_trained()
    st = jload(STATUS, {})
    n = changes_since(ref) if cur else None
    if st.get('state') == 'failed' and st.get('labels_snapshot') is not None:
        since_fail = changes_since(st['labels_snapshot'])
        if since_fail < NEW_LABELS:
            return f'last cycle failed ({st.get("why", "")[:80]}); waiting for {NEW_LABELS - since_fail} more label changes'
    if cur is None:
        return ''
    age = (time.time() - cur.get('promoted_t', 0)) / 86400
    if n >= NEW_LABELS or (age >= WEEK_DAYS and n > 0):
        return ''
    return f'{n} label changes since the model in use (needs {NEW_LABELS}, or {WEEK_DAYS} days and any change)'


def step(name, cmd, env=None, timeout=4 * 3600):
    log(f'{name}: {" ".join(os.path.basename(c) if c.startswith("/") else c for c in cmd[1:])}')
    r = subprocess.run(cmd, cwd=PL, capture_output=True, text=True, timeout=timeout, env=env)
    tail = '\n'.join((r.stdout + r.stderr).strip().splitlines()[-6:])
    log(f'  exit {r.returncode}\n    ' + tail.replace('\n', '\n    '))
    if r.returncode != 0:
        raise RuntimeError(f'{name} failed: {tail.splitlines()[-1] if tail else r.returncode}')
    return r.stdout


def newest_run(suffix):
    runs = sorted(d for d in os.listdir(f'{mc.OUT}/runs') if '_' in d and d.split('_', 1)[1] == suffix)
    return runs[-1] if runs else None


def gates(cv, sh, base, cur_cv):
    g = []
    g.append(('beats DTW', cv['top1'] >= base['top1'] + G_BEAT and cv['top3'] >= base['top3'],
              f"top-1 {cv['top1']:.3f} vs DTW {base['top1']:.3f} (+{G_BEAT} needed), top-3 {cv['top3']:.3f} vs {base['top3']:.3f}"))
    worst = min((cv['per_fold'][f]['top3'] - base['per_fold'][f]['top3'], f) for f in cv['per_fold'])
    g.append(('no group hurt', worst[0] >= -G_GROUP, f'worst signer group {worst[1]}: top-3 {worst[0]:+.3f} vs DTW'))
    if cur_cv:
        g.append(('not worse than the model in use', cv['top1'] >= cur_cv['top1'] - G_DRIFT and cv['top3'] >= cur_cv['top3'] - G_DRIFT,
                  f"top-1 {cv['top1']:.3f} / top-3 {cv['top3']:.3f} vs in use {cur_cv['top1']:.3f} / {cur_cv['top3']:.3f}"))
    fs = sorted(sh['per_fold'])                                  # the fold(s) the shuffled run covered
    wavg = lambda d: sum(d[f]['top1'] * d[f]['n'] for f in fs) / sum(d[f]['n'] for f in fs)
    dtw, real = wavg(base['per_fold']), wavg(cv['per_fold'])
    raw = sh.get('label_free', {}).get('top1', 0.0)
    lf = max(dtw, raw)
    g.append(('alarm caught', sh['top1'] <= lf + G_ALARM_ABOVE and real - sh['top1'] >= G_ALARM_GAP,
              f"fold {','.join(fs)}: shuffled-label top-1 {sh['top1']:.3f} (must be <= label-free {lf:.3f} + {G_ALARM_ABOVE}; "
              f"DTW {dtw:.3f}, raw features {raw:.3f}) and candidate {real:.3f} (must be >= shuffled + {G_ALARM_GAP})"))
    return g


def cycle(force):
    read_status()                                               # clear a cycle that died without finishing
    why = busy() or ('' if force else due())
    if why:
        print('not started:', why); return 0
    open(LOCK, 'w').write(str(os.getpid()))
    snap = train_labels()
    st = dict(state='running', started=time.strftime('%Y-%m-%d %H:%M:%S'), started_t=time.time(), step='', pid=os.getpid())
    jsave(STATUS, st)
    try:
        mc.be_polite()
        for name, cmd in [('features', [PY, f'{PL}/matcher_features.py', '--workers', '2']),
                          ('dtw baseline', [PY, f'{PL}/matcher_eval.py', 'baseline']),
                          ('candidate cv', [PYT, f'{PL}/matcher_train.py', 'cv']),
                          ('alarm (shuffled labels)', [PYT, f'{PL}/matcher_train.py', 'cv', '--folds', '0', '--shuffle-labels']),
                          ('candidate final', [PYT, f'{PL}/matcher_train.py', 'final'])]:
            st['step'] = name; jsave(STATUS, st)
            step(name, cmd)
            b = busy() if name != 'candidate final' else ''
            if b.startswith('cutting job') or b.startswith('after-review'):
                raise RuntimeError(f'stopped: {b} started meanwhile (it needs the CPU and memory); will try again later')
        base = jload(f'{mc.OUT}/baseline.json')
        cv = jload(f'{mc.OUT}/runs/{newest_run("cv")}/cv.json')
        cv_run = newest_run('cv')
        sh = jload(f'{mc.OUT}/runs/{newest_run("cv_shuffled")}/cv.json')
        final = newest_run('final')
        cur, _ = last_trained()
        G = gates(cv, sh, base, cur.get('cv') if cur else None)
        st['step'] = 'downstream checks'; jsave(STATUS, st)
        env = dict(os.environ, TSL_MATCHER_CANDIDATE=final)
        try:
            step('downstream (check_all --full with the candidate)', [PY, f'{PL}/check_all.py', '--full'], env=env, timeout=10 * 3600)   # check_all --full: shift selftest + raw alarm per school (Chonburi ~3 h)
            G.append(('downstream', True, 'check_all.py --full passed with the candidate'))
        except RuntimeError as e:
            G.append(('downstream', False, str(e)[:200]))
        for n, ok, msg in G:
            log(f'  gate {"PASS" if ok else "FAIL"} {n}: {msg}')
        rec = dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), run=final, cv_run=cv_run,
                   cv={k: cv[k] for k in ('n', 'top1', 'top3', 'top5', 'per_fold')},
                   dtw={k: base[k] for k in ('top1', 'top3', 'top5')}, shuffled_top1=sh['top1'],
                   gates=[dict(name=n, ok=ok, msg=m) for n, ok, m in G], n_train_labels=len(snap))
        json.dump(snap, open(f'{mc.OUT}/runs/{final}/train_labels.json', 'w'))
        failed = [n for n, ok, _ in G if not ok]
        rec['promoted'] = not failed
        os.makedirs(os.path.dirname(HIST), exist_ok=True)
        open(HIST, 'a').write(json.dumps(rec) + '\n')
        if failed:
            raise RuntimeError('gate(s) failed: ' + ', '.join(failed) + '; the matcher in use is unchanged')
        prev = jload(CUR)
        jsave(CUR, dict(run=final, promoted=rec['time'], promoted_t=time.time(), cv=rec['cv'], dtw=rec['dtw'],
                        previous=prev['run'] if prev else 'dtw'))
        msg = (f"matcher updated: top-1 {base['top1']:.0%} -> {cv['top1']:.0%}, top-3 {base['top3']:.0%} -> {cv['top3']:.0%} "
               f"on signers it never saw (vs the current DTW matcher)")
        log('PROMOTED ' + final + ': ' + msg)
        git_commit(f'Matcher promoted: {final} ({msg})')
        jsave(STATUS, dict(state='promoted', ended=rec['time'], run=final, message=msg))
        return 0
    except Exception as e:
        log(f'FAILED: {e}')
        if os.path.exists(HIST):
            git_commit('Matcher learning cycle: not promoted')
        jsave(STATUS, dict(state='failed', ended=time.strftime('%Y-%m-%d %H:%M:%S'), why=str(e)[:300],
                           step=st.get('step'), labels_snapshot=snap if 'gate' in str(e) else None))
        return 1
    finally:
        if os.path.exists(LOCK):
            os.remove(LOCK)


def git_commit(msg):
    g = lambda *a: subprocess.run(['git', '-C', H, *a], capture_output=True, text=True)
    g('add', HIST)
    if g('diff', '--cached', '--quiet').returncode != 0:
        g('commit', '-q', '-m', msg + '\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>')


def check():
    cur = jload(CUR)
    if not cur:
        print('no learned matcher promoted: DTW in use'); return 0
    import numpy as np
    import matcher_infer as mi
    m = mi.Matcher(f'{mc.OUT}/runs/{cur["run"]}')
    with np.load(mc.FEATS) as z:                                # read once (z['X'] re-reads the whole array)
        X, C = z['X'], z['clips']
    ix = {str(c): i for i, c in enumerate(C)}
    pick = [c for c in list(m.cache)[:: max(1, len(m.cache) // 20)]][:20]
    d = max(float(np.abs(m._one(X[ix[c]].astype(np.float32)) - m.E[m.cache[c]]).max()) for c in pick if c in ix)
    ok = d < 2e-3                                               # embeddings are stored as float16
    print(f'matcher {cur["run"]}: numpy fingerprints vs saved, max difference {d:.1e} -> {"PASS" if ok else "FAIL"}')
    return 0 if ok else 1


def status():
    cur, ref = last_trained()
    st = read_status()
    print('in use:', cur['run'] if cur else 'DTW (no learned model promoted)')
    if cur:
        print(f"  promoted {cur['promoted']}: top-1 {cur['cv']['top1']:.3f} top-3 {cur['cv']['top3']:.3f} (DTW {cur['dtw']['top1']:.3f} / {cur['dtw']['top3']:.3f})")
        print('  label changes since:', changes_since(ref))
    print('last cycle:', {k: v for k, v in st.items() if k != 'labels_snapshot'})
    print('next cycle:', due() or 'due', '|', busy() or 'machine free')


def rollback(to):
    cur = jload(CUR)
    to = to or (cur or {}).get('previous', 'dtw')
    if to == 'dtw':
        if os.path.exists(CUR):
            os.rename(CUR, CUR + f'.rolled_back_{time.strftime("%Y%m%d-%H%M%S")}')
        print('rolled back to DTW')
    else:
        if not os.path.isdir(f'{mc.OUT}/runs/{to}'):
            sys.exit(f'no run {to}')
        jsave(CUR, dict(cur or {}, run=to, promoted=time.strftime('%Y-%m-%d %H:%M:%S'), previous=(cur or {}).get('run', 'dtw')))
        print('rolled back to', to)
    open(HIST, 'a').write(json.dumps(dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), rollback_to=to)) + '\n')
    git_commit(f'Matcher rolled back to {to}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['maybe', 'status', 'check', 'rollback'])
    ap.add_argument('arg', nargs='?'); ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    os.makedirs(f'{mc.OUT}/runs', exist_ok=True)
    sys.exit({'maybe': lambda: cycle(a.force), 'status': lambda: status() or 0, 'check': check,
              'rollback': lambda: rollback(a.arg) or 0}[a.cmd]())
