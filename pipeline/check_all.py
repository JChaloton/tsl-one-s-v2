"""Run every check of the V2 pipeline with one command and say PASS or FAIL.

usage: check_all.py           quick checks (~1 min; safe at any time)
       check_all.py --full    also the slow known-answer tests (~15-40 min)
       (run with ~/miniconda3/envs/video_trim_gpu/bin/python; log: work/check_all.log)

Quick
  manifest          manifest/check_v2_manifest.py: the manifest's V2 tables are current and consistent
  manifest-alarm    manifest/check_v2_manifest.py --selftest: that check catches each injected fault
  decisions         check_decisions.py --quick: every review decision is applied (A)
  spoken-alarm      spoken_confirm.py --selftest: the spoken-word acceptance stops each injected fault
  gloss-once-alarm  gloss_once.py --selftest: a gloss twice for one signer always reaches review
  matcher           matcher_auto.py check: the promoted learned matcher (if any) loads and gives its saved fingerprints
  retakes           validate_retakes.py: retake groups (report only; problems are listed for review)
Full (adds)
  decisions-full    check_decisions.py: A + held-out test (B) + regression against the baseline (C)
  shift-selftest    selftest_shift.py: the aligner undoes injected positional shifts; FAIL if any renamed clip
                    would be labelled wrong without review (silent_wrong) or a clean clip is broken
  splits            validate_splits.py: the saved splits of long clips (report only)
  raw-alarm <school> raw_selftest.py for every school cut from the originals up to the verdict
                    (skipped while a cutting job is running: it would compete for the same files and CPU)

Never runs while an after-review update is rewriting the labels (work/after_review.lock); stops instead.
Exit code: 0 = every check passed, 1 = a check failed or could not run.
"""
import csv, glob, os, signal, subprocess, sys, time

H = os.path.expanduser('~/tsl-one-s-v2')
PL = f'{H}/pipeline'
PY = os.path.expanduser('~/miniconda3/envs/video_trim_gpu/bin/python')
# the full Chonburi raw_selftest (12 tests, each re-running raw_slots + raw_verdict) took about 3 h on 2026-12-07
RAW_ALARM_TIMEOUT = 5 * 3600
LOG = f'{H}/work/check_all.log'
sys.path.insert(0, PL)


def log(msg):
    print(msg, flush=True)
    with open(LOG, 'a') as fh:
        fh.write(msg + '\n')


def update_running():
    lock = f'{H}/work/after_review.lock'
    if not os.path.exists(lock):
        return False
    pid = open(lock).read().strip()
    return pid.isdigit() and os.path.exists(f'/proc/{pid}')


def run(cmd, timeout):
    t = time.time()
    # own process group: on a timeout the whole group is stopped, not only the direct child (2026-12-08: a timed-out
    # raw_selftest left its raw_verdict child running on its own)
    p = subprocess.Popen(cmd, cwd=PL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try:
        out, _ = p.communicate(timeout=timeout)
        return p.returncode, out.strip(), time.time() - t
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGTERM); p.wait(30)
        except Exception:
            os.killpg(p.pid, signal.SIGKILL)
        return 124, f'timed out after {timeout} s', time.time() - t


def shift_verdict(rc, out):
    """selftest_shift.py always exits 0; its CSV holds the answer."""
    if rc != 0:
        return 'FAIL', out
    rows = list(csv.DictReader(open(f'{H}/work/selftest_shift.csv')))
    if not rows:
        return 'FAIL', 'no test cases ran'
    sw = sum(int(r['silent_wrong']) for r in rows); br = sum(int(r['broke_clean_clips']) for r in rows)
    fixed = sum(int(r['fixed']) for r in rows); ren = sum(int(r['renamed']) for r in rows)
    msg = f'{len(rows)} cases: fixed {fixed}/{ren} renamed clips, silent_wrong {sw}, broke_clean_clips {br}'
    return ('FAIL' if sw or br else 'PASS'), msg


def main():
    full = '--full' in sys.argv
    if update_running():
        print('an after-review update is rewriting the labels right now; run the checks after it'); return 1
    steps = [
        ('manifest', [PY, f'{H}/manifest/check_v2_manifest.py'], 300, 'check'),
        ('manifest-alarm', [PY, f'{H}/manifest/check_v2_manifest.py', '--selftest'], 900, 'check'),
        ('decisions', [PY, f'{PL}/check_decisions.py', '--quick'], 300, 'check'),
        ('spoken-alarm', [PY, f'{PL}/spoken_confirm.py', '--selftest'], 300, 'check'),
        ('matcher', [PY, f'{PL}/matcher_auto.py', 'check'], 300, 'check'),
        ('gloss-once-alarm', [PY, f'{PL}/gloss_once.py', '--selftest'], 120, 'check'),
        ('retakes', [PY, f'{PL}/validate_retakes.py'], 300, 'report'),
    ]
    skipped = []
    if full:
        steps[2] = ('decisions-full', [PY, f'{PL}/check_decisions.py'], 1800, 'check')
        steps += [('shift-selftest', [PY, f'{PL}/selftest_shift.py'], 3600, 'shift'),
                  ('splits', [PY, f'{PL}/validate_splits.py'], 1800, 'report')]
        import job_watch
        busy = job_watch.jobs()
        for v in sorted(glob.glob(f'{H}/work/raw/verdict/*.csv')):
            school = os.path.basename(v)[:-4]
            if school.endswith('_missing'):
                continue
            if busy:
                skipped.append(f'raw-alarm {school}: skipped, a cutting job is running ({busy[0]["script"]} pid {busy[0]["pid"]})')
            else:
                steps.append((f'raw-alarm {school}', [PY, f'{PL}/raw_selftest.py', school], RAW_ALARM_TIMEOUT, 'check'))
    log(f'\n=== check_all {"--full " if full else ""}{time.strftime("%Y-%m-%d %H:%M:%S")}')
    res = []
    for name, cmd, timeout, kind in steps:
        print(f'... {name}', flush=True)
        rc, out, sec = run(cmd, timeout)
        if kind == 'shift':
            verdict, msg = shift_verdict(rc, out)
        else:
            verdict = ('PASS' if rc == 0 else 'FAIL') if kind == 'check' else ('REPORT' if rc == 0 else 'FAIL')
            keep = [l for l in out.splitlines() if any(k in l for k in ('FAIL', 'MISSED', 'RESULT', 'SELFTEST', 'WORSE'))]
            msg = '\n'.join((keep if verdict != 'REPORT' else []) or out.splitlines()[-6:])
        res.append((name, verdict))
        log(f'{verdict:6s} {name} ({sec:.0f} s)\n    ' + msg.replace('\n', '\n    '))
    for s in skipped:
        log(f'SKIP   {s}')
    failed = [n for n, v in res if v == 'FAIL']
    log(f'RESULT: {"FAIL (" + ", ".join(failed) + ")" if failed else "PASS"}'
        + (f'; {len(skipped)} skipped' if skipped else '') + ' (log: work/check_all.log)')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
