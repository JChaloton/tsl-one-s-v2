"""One command after a review session: apply your decisions everywhere and check them.

usage: after_review.py [--no-wait] [--quick] [--if-new] [--watch [--idle 15] [--once]]
  (run with ~/miniconda3/envs/video_trim_gpu/bin/python, from anywhere)

Steps, stopping at the first failure:
  1 align_v2.py      your decisions as fixed points and references          (~5 min)
  2 finalize_v2.py   your decisions as final labels; unsafe ones sent back
  3 label_extra.py   the unnamed pieces / 9999 / Need processing clips
  4 spoken_confirm.py  review items where the spoken word in the original agrees with the aligner -> 'spoken'
                     (3% blind audit; a wrong audit or known answer blocks the school; see its doc)
  4b gloss_once.py   a gloss labelled on two clips of one signer: the automatic label(s) back to review
  5 review_queue.py  the queue (decided clips stay in it)
  6 build_review.py  the review page items (an open page asks you to reload)
  7 check_decisions.py   A applied, B held-out, C regression vs baseline (~1-2 min; --quick: only A)

Safeguards:
  - waits while a pipeline/raw_* job (cutting from the originals) is running, because raw_place.py reads
    work/v2_labels.csv, which step 2 rewrites (--no-wait: refuse instead of waiting)
  - only one run at a time (work/after_review.lock)
  - a git commit of everything tracked (decisions.csv, code, small tables) is made first, so each update has a
    restore point in history; a git problem is logged and shown but never blocks the update
  - the outputs are backed up first (work/backup_after_review/<time>/, the last 5 kept)
  - if a step fails, or the check fails, the backup is restored, so the page and the tables never mix old and new
    results and never hold labels that failed the check (the rejected outputs are kept in <backup>/rejected/)
  - --if-new: do nothing if decisions.csv / splits.csv have not changed since the last successful run
  - --watch: keep running in the background; whenever there are new decisions and you have not saved one for
    --idle minutes (so the page is not rebuilt in the middle of your session), run the whole chain
    (--once: stop after the first run)
After a passing run the manifest's V2 tables are rebuilt and checked (manifest/build_v2_tables.py,
check_v2_manifest.py); a problem there is logged and shown but does not undo the labels. Then the learned pose
matcher may start a learning cycle in the background (matcher_auto.py maybe: only when due and the machine is free).
Log: work/after_review.log. Exit code 0 = all passed, 1 = a step or the check failed (outputs restored).

For the review page (Exit button, review/serve.py):
  work/after_review.status.json   live state: waiting / running / passed / failed / interrupted, the steps with
                                   their expected and actual times and sub-progress, the check result
  work/after_review.timings.json  how long each step took on this computer (for the ETA; updated every run)
  --recover                       if the last run was cut off (computer or WSL closed in the middle), put the backed
                                   up outputs back and mark it 'interrupted' (serve.py calls this at start)
"""
import argparse, glob, json, os, re, shutil, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import job_watch

H = os.path.expanduser('~/tsl-one-s-v2')
PY = os.path.expanduser('~/miniconda3/envs/video_trim_gpu/bin/python')
PL = f'{H}/pipeline'
LOCK = f'{H}/work/after_review.lock'
STAMP = f'{H}/work/after_review.last_ok'          # only a run that PASSED: its decisions are in the labels
ATTEMPT = f'{H}/work/after_review.last_try'       # any finished run (so --watch does not retry a failure forever)
LOG = f'{H}/work/after_review.log'
BK = f'{H}/work/backup_after_review'
OUTPUTS = ['audit_v2/full/align.csv', 'work/v2_labels.csv', 'work/v2_review_queue.csv', 'work/v2_extra_labels.csv',
           'review/items.json']
STATUS = f'{H}/work/after_review.status.json'
TIMINGS = f'{H}/work/after_review.timings.json'
RESULT = f'{H}/work/decision_check/result.json'
LABEL = dict(align='Re-aligning every take with your decisions', finalize='Final labels', queue='Review queue',
             extras='Unnamed pieces and placeholders', spoken='Spoken word + aligner agreement (with audit)',
             once='One gloss per signer (doubles back to review)',
             page='Review page items', check='Checking your decisions (held-out test)')
DEFAULT_S = dict(align=300, finalize=15, queue=3, extras=60, spoken=20, once=5, page=25, check=75)
PROGRESS = re.compile(r'^progress (\d+)/(\d+)')
STEPS = [
    ('align', [PY, f'{PL}/align_v2.py', f'{H}/audit_v2/pairwise', f'{H}/audit_v2/full/align.csv', '--skip', '0.2', '--prior', '0.1']),
    ('finalize', [PY, f'{PL}/finalize_v2.py', f'{H}/audit_v2/full/align.csv', f'{H}/work/v2_labels.csv']),
    ('extras', [PY, f'{PL}/label_extra.py', f'{H}/work/v2_extra_labels.csv']),
    ('spoken', [PY, f'{PL}/spoken_confirm.py']),
    ('once', [PY, f'{PL}/gloss_once.py']),
    ('queue', [PY, f'{PL}/review_queue.py']),
    ('page', [PY, f'{H}/review/build_review.py']),
]


def log(msg):
    line = f'{time.strftime("%Y-%m-%d %H:%M:%S")} {msg}'
    print(line, flush=True)
    with open(LOG, 'a') as fh:
        fh.write(line + '\n')


def write_status(st):
    st['updated'] = time.time()
    tmp = STATUS + '.tmp'
    json.dump(st, open(tmp, 'w'), indent=1)
    os.replace(tmp, STATUS)


def read_status():
    try:
        return json.load(open(STATUS))
    except (OSError, ValueError):
        return {}


def alive(pid):
    return bool(pid) and os.path.exists(f'/proc/{pid}')


def raw_jobs():
    """the running cutting-from-originals jobs, one line each (see job_watch.py)."""
    return [f"{j['pid']} {j['cmd'][:150]}" for j in job_watch.jobs()]


def inputs_mtime():
    return max(os.path.getmtime(f) for f in (f'{H}/review/decisions.csv', f'{H}/review/splits.csv') if os.path.exists(f))


def has_new(stamp=None):
    stamp = stamp or STAMP
    return not os.path.exists(stamp) or inputs_mtime() > os.path.getmtime(stamp)


def touch(path, t):
    open(path, 'w').write(str(t)); os.utime(path, (t, t))


GIT_MAX_MB = 25                                   # a bigger file in a commit means .gitignore missed some data


def git_snapshot(why):
    """commit everything git tracks (code, decisions.csv, small tables; .gitignore keeps data out) before the update,
    so every update has a restore point in git history. -> '' if done or nothing to commit, else a warning.
    Never blocks the update: the outputs have their own backup (backup() below)."""
    def g(*args):
        return subprocess.run(['git', '-C', H, *args], capture_output=True, text=True, timeout=120)
    try:
        if g('rev-parse', '--git-dir').returncode != 0:
            return 'not a git repository; no snapshot made'
        if g('add', '-A').returncode != 0:
            return 'git add failed; no snapshot made'
        staged = [f for f in g('diff', '--cached', '--name-only', '-z').stdout.split('\0') if f]
        if not staged:
            return ''
        big = [f for f in staged if os.path.isfile(f'{H}/{f}') and os.path.getsize(f'{H}/{f}') > GIT_MAX_MB * 2**20]
        if big:
            g('reset', '-q')
            return f'snapshot skipped: files over {GIT_MAX_MB} MB would be committed ({", ".join(big[:3])}); add them to .gitignore'
        r = g('commit', '-q', '-m', f'Snapshot before after-review update: {why}')
        if r.returncode != 0:
            return 'git commit failed: ' + (r.stderr or r.stdout).strip()[:200]
        log(f'git snapshot {g("rev-parse", "--short", "HEAD").stdout.strip()}: {len(staged)} file(s) committed ({why})')
        return ''
    except (OSError, subprocess.SubprocessError) as e:
        return f'git snapshot failed ({type(e).__name__})'


def refresh_manifest():
    """after a passing run: rebuild the manifest's V2 tables from the new labels and check them.
    -> '' if both passed, else a warning (the labels themselves passed, so they are kept)."""
    for script in ('build_v2_tables.py', 'check_v2_manifest.py'):
        try:
            r = subprocess.run([PY, f'{H}/manifest/{script}'], capture_output=True, text=True, timeout=900)
        except (OSError, subprocess.SubprocessError) as e:
            return f'manifest {script} could not run ({type(e).__name__})'
        out = (r.stdout + r.stderr).strip()
        log(f'manifest {script}: {"ok" if r.returncode == 0 else "FAILED"}\n    ' + out.replace('\n', '\n    ')[-1500:])
        if r.returncode != 0:
            fail = [l.strip() for l in out.splitlines() if 'FAIL' in l and 'RESULT' not in l] or out.splitlines()[-1:]
            return f'manifest {script} failed: ' + ' / '.join(fail)[:400]
    return ''


def start_matcher_cycle():
    """after a passing run: let the learned matcher learn from the new labels if a cycle is due (matcher_auto.py
    decides; it waits for cutting jobs and free memory). Runs detached, so the Exit dialog does not wait for it.
    -> the matcher's last status, for the Exit dialog."""
    try:
        subprocess.Popen([PY, f'{PL}/matcher_auto.py', 'maybe'], cwd=PL, start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=open(f'{H}/work/matcher_auto.stderr.log', 'a'))
    except OSError as e:
        log(f'WARNING matcher cycle not started ({type(e).__name__})')
    try:
        sys.path.insert(0, PL)
        import matcher_auto
        st = matcher_auto.read_status() or None                 # a cycle that died shows as 'interrupted'
        if st:
            st.pop('labels_snapshot', None)
        return st
    except Exception as e:
        log(f'WARNING matcher status not read ({type(e).__name__})')
        return None


def backup():
    d = f'{BK}/{time.strftime("%Y%m%d-%H%M%S")}'
    os.makedirs(d)
    for p in OUTPUTS:
        dst = f'{d}/{p}'
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(f'{H}/{p}', dst)
    open(f'{d}/COMPLETE', 'w').close()                          # a backup cut off half-way is never restored
    for old in sorted(glob.glob(f'{BK}/*'))[:-5]:
        shutil.rmtree(old)
    return d


def restore(d):
    if not os.path.exists(f'{d}/COMPLETE'):
        log(f'NOT restored: backup {d} is incomplete'); return False
    for p in OUTPUTS:
        tmp = f'{H}/{p}.restore.tmp'
        shutil.copy2(f'{d}/{p}', tmp); os.replace(tmp, f'{H}/{p}')
    log(f'outputs restored from {d}')
    return True


def recover():
    """a run that was cut off (its process is gone but the status says waiting/running): undo it."""
    st = read_status()
    if st.get('state') not in ('waiting', 'running') or alive(st.get('pid')):
        return False
    if st.get('state') == 'running' and st.get('backup'):
        ok = restore(st['backup'])
        st['message'] = ('The last update was cut off (the computer or WSL was closed during it). '
                         + ('The labels from before it are back; ' if ok else 'The backup was incomplete; ')
                         + 'run the check again.')
    else:
        st['message'] = 'The last update was cut off while it was waiting to start; nothing was changed.'
    st['state'] = 'interrupted'; st['ended'] = time.time()
    write_status(st)
    if os.path.exists(LOCK):
        os.remove(LOCK)
    log('recover: ' + st['message'])
    return True


def timings():
    t = dict(DEFAULT_S)
    try:
        t.update(json.load(open(TIMINGS)))
    except (OSError, ValueError):
        pass
    return t


def run_step(st, k, cmd):
    """run one step, updating its sub-progress from 'progress i/n' lines; -> (returncode, output)"""
    step = st['steps'][k]
    step.update(state='running', started=time.time()); write_status(st)
    env = dict(os.environ, PIPELINE_PROGRESS='1')
    p = subprocess.Popen(cmd, cwd=PL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, bufsize=1)
    out = []
    for line in p.stdout:
        m = PROGRESS.match(line)
        if m:
            step['frac'] = int(m.group(1)) / max(int(m.group(2)), 1); write_status(st)
        else:
            out.append(line.rstrip())
    rc = p.wait()
    step.update(state='ok' if rc == 0 else 'failed', ended=time.time(), frac=1.0)
    write_status(st)
    return rc, '\n'.join(out)


def run(a):
    if a.if_new and not (has_new() and has_new(ATTEMPT)):
        print('no new decisions since the last run; nothing to do'); return 0
    try:
        fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode()); os.close(fd)
    except FileExistsError:
        pid = open(LOCK).read().strip()
        if pid.isdigit() and alive(pid):
            print(f'another after_review run is going (pid {pid}); stop'); return 1
        recover()
        if os.path.exists(LOCK):
            os.remove(LOCK)                                     # left by a run that died
        return run(a)
    T = timings()
    names = [n for n, _ in STEPS] + ['check']
    st = dict(state='waiting', pid=os.getpid(), started=time.time(), backup='', message='', result=None,
              n_decisions=sum(1 for _ in open(f'{H}/review/decisions.csv')) - 1,
              steps=[dict(name=n, label=LABEL[n], expected=T[n], state='pending', frac=0.0) for n in names])
    if a.quick:
        st['steps'][-1].update(label='Checking your decisions (quick)', expected=8)
    try:
        write_status(st)
        waited, warned = False, set()
        while True:
            J = job_watch.jobs()
            if not J:
                break
            lines = [f"{j['pid']} {j['cmd'][:150]}" for j in J]
            if a.no_wait:
                st.update(state='failed', ended=time.time(), message='A cutting-from-originals job is running; not started.',
                          raw_info=J)
                write_status(st)
                log('a cutting-from-originals job is running; not started (--no-wait):\n  ' + '\n  '.join(lines))
                return 1
            if not waited:
                log('waiting for the cutting-from-originals job to finish:\n  ' + '\n  '.join(lines[:2]))
                waited = True
            for j in J:
                if j['stalled'] and j['pid'] not in warned:
                    warned.add(j['pid'])
                    log(f"STALLED? {j['script']} pid {j['pid']}: no CPU and no log line for {j['idle_s'] // 60} min; "
                        f"waiting on it may never end. Last log line: {j['log_last']}")
            st['message'] = 'Waiting for the cutting-from-originals job to finish (it reads the label table).'
            st['raw_jobs'] = lines[:2]; st['raw_info'] = J; st['wait_started'] = st.get('wait_started') or time.time()
            write_status(st)
            time.sleep(30)
        st.pop('raw_info', None)
        stamp_at = time.time()
        warn = git_snapshot(f"{st['n_decisions']} decisions")
        if warn:
            log('WARNING ' + warn); st['git_warning'] = warn
        d = backup()
        st.update(state='running', backup=d, message='', run_started=time.time()); write_status(st)
        log(f'start; outputs backed up to {d}')
        for k, (name, cmd) in enumerate(STEPS):
            rc, out = run_step(st, k, cmd)
            tail = '\n'.join(out.strip().splitlines()[-4:])
            log(f'{name}: {"ok" if rc == 0 else "FAILED"} ({st["steps"][k]["ended"] - st["steps"][k]["started"]:.0f} s)\n    '
                + tail.replace('\n', '\n    '))
            if rc != 0:
                restore(d)
                touch(ATTEMPT, stamp_at)
                st.update(state='failed', ended=time.time(), message=f'Step "{LABEL[name]}" failed; the labels from before are back.',
                          error=tail)
                write_status(st); return 1
        cmd = [PY, f'{PL}/check_decisions.py'] + (['--quick'] if a.quick else [])
        rc, out = run_step(st, len(STEPS), cmd)
        keep = [l for l in out.splitlines() if l.startswith(('A.', '  without', '  with ', 'C.', '  FAIL', '  NOT USED', 'RESULT'))
                or 'WORSE' in l or 'SILENT' in l]
        log('check:\n    ' + '\n    '.join(keep))
        try:
            st['result'] = json.load(open(RESULT))
        except (OSError, ValueError):
            st['result'] = None
        if not a.quick:                                         # learn this computer's step times (for the ETA)
            T.update({s['name']: round(s['ended'] - s['started'], 1) for s in st['steps'] if s.get('ended')})
            json.dump(T, open(TIMINGS, 'w'), indent=1)
        touch(ATTEMPT, stamp_at)
        if rc != 0:
            rej = f'{d}/rejected'
            for p in OUTPUTS:
                os.makedirs(os.path.dirname(f'{rej}/{p}'), exist_ok=True); shutil.copy2(f'{H}/{p}', f'{rej}/{p}')
            restore(d)
            st.update(state='failed', ended=time.time(), rejected=rej,
                      message='The check failed, so the labels from before are back (the new ones are kept for a look).')
            write_status(st)
            log(f'CHECK FAILED: the previous labels are back; the new ones are in {rej}. Look at the FAIL lines; if the '
                'changes are right, run check_decisions.py --accept and then after_review.py again')
            return 1
        touch(STAMP, stamp_at)
        try:
            st['spoken'] = json.load(open(f'{H}/work/spoken_confirm.json'))
        except (OSError, ValueError):
            st['spoken'] = None
        mwarn = refresh_manifest()
        if mwarn:
            log('WARNING ' + mwarn); st['manifest_warning'] = mwarn
        st['matcher'] = start_matcher_cycle()
        st.update(state='passed', ended=time.time(), message='Your decisions are in the labels, and every answer found before is still found.')
        write_status(st)
        log('done: all passed')
        return 0
    except BaseException as e:                                  # killed / error: never leave half-written outputs
        if st.get('state') == 'running' and st.get('backup'):
            restore(st['backup'])
        st.update(state='failed', ended=time.time(), message=f'Stopped ({type(e).__name__}); the labels from before are back.')
        write_status(st)
        raise
    finally:
        if os.path.exists(LOCK) and open(LOCK).read().strip() == str(os.getpid()):
            os.remove(LOCK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-wait', action='store_true'); ap.add_argument('--quick', action='store_true')
    ap.add_argument('--if-new', action='store_true'); ap.add_argument('--watch', action='store_true')
    ap.add_argument('--idle', type=float, default=15, help='minutes without a new decision before a --watch run')
    ap.add_argument('--once', action='store_true', help='with --watch: stop after the first run')
    ap.add_argument('--recover', action='store_true', help='only undo a run that was cut off, then stop')
    a = ap.parse_args()
    if a.recover:
        print('recovered an interrupted run' if recover() else 'nothing to recover'); return 0
    if a.watch:
        a.if_new = True
        log(f'watching for new decisions (runs after {a.idle:g} min without a save)')
        while True:
            if has_new() and has_new(ATTEMPT) and time.time() - inputs_mtime() >= a.idle * 60:
                rc = run(a)
                if a.once:
                    return rc
            time.sleep(60)
    return run(a)


if __name__ == '__main__':
    import signal
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))     # SIGTERM -> SystemExit -> the backup is restored
    sys.exit(main())
