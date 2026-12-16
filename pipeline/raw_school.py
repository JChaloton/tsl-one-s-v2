"""Run every step of the originals pipeline for one school, in order, stopping at the first failure.

usage: raw_school.py SCHOOL [--from STEP] [--to STEP] [--cats 25,08] [--workers 5]
Steps: asr words pose place signer slots sync gate verdict selftest review
  asr       raw_asr.py      (whisper env, GPU)
  words     raw_words.py
  pose      raw_pose.py --migrate   (pose of the originals; the slow step)
  place     raw_place.py    (existing clips located in the originals)
  signer    raw_signer.py
  slots     raw_slots.py
  sync      raw_sync.py     (cameras recorded at the same moment)
  gate      raw_gate.py     (known-answer gate)
  verdict   raw_verdict.py
  selftest  raw_selftest.py (alarm test; a failure stops here: nothing of this school goes to review)
  review    raw_review_build.py for every school that has a verdict
Log: work/raw/logs/<school>.log
"""
import argparse, glob, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import raw_common as rc

HERE = os.path.dirname(os.path.abspath(__file__))
ENV = os.path.expanduser('~/miniconda3/envs')
PY = f'{ENV}/video_trim_gpu/bin/python'
WPY = f'{ENV}/whisper/bin/python'
WLIB = ':'.join(sorted(glob.glob(f'{ENV}/whisper/lib/python3.11/site-packages/nvidia/*/lib')))
STEPS = ['asr', 'words', 'pose', 'place', 'signer', 'slots', 'sync', 'gate', 'verdict', 'selftest', 'review']


def cmd(step, a):
    s = a.school
    cats = ['--cats', a.cats] if a.cats else []
    if step == 'asr':
        return [WPY, f'{HERE}/raw_asr.py', '--school', s] + cats
    if step == 'pose':
        return [PY, f'{HERE}/raw_pose.py', '--school', s, '--migrate', '--workers', str(a.workers)] + cats
    if step == 'review':
        done = sorted(os.path.basename(f)[:-4] for f in glob.glob(f'{rc.W}/verdict/*.csv') if not f.endswith('_missing.csv'))
        return [PY, f'{HERE}/raw_review_build.py'] + done
    return [PY, f'{HERE}/raw_{step}.py', s]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('school'); ap.add_argument('--from', dest='frm', default='asr'); ap.add_argument('--to', default='review')
    ap.add_argument('--cats', default=''); ap.add_argument('--workers', type=int, default=5)
    a = ap.parse_args()
    rc.guard_readonly(); rc.guard_space()
    os.makedirs(f'{rc.W}/logs', exist_ok=True)
    log = open(f'{rc.W}/logs/{a.school}.log', 'a')
    env = dict(os.environ)
    for st in STEPS[STEPS.index(a.frm):STEPS.index(a.to) + 1]:
        c = cmd(st, a)
        e = dict(env, LD_LIBRARY_PATH=WLIB + ':' + env.get('LD_LIBRARY_PATH', '')) if st == 'asr' else env
        t0 = time.time()
        msg = f"== {time.strftime('%Y-%m-%d %H:%M:%S')} {st}: {' '.join(c)}"
        rc.log(msg); log.write(msg + '\n'); log.flush()
        r = subprocess.run(c, env=e, stdout=log, stderr=subprocess.STDOUT)
        rc.log(f'   {st} exit {r.returncode} in {(time.time() - t0) / 60:.1f} min')
        if r.returncode:
            rc.log(f'STOPPED at {st}; see {rc.W}/logs/{a.school}.log')
            sys.exit(r.returncode)
    rc.log('all steps done')
