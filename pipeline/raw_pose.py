"""Step 2: pose of the original recordings, keyed by rid (pose_orig/<rid>.npz), with checks.

usage: raw_pose.py --school SCHOOL [--cats 25,08] [--workers 5] [--migrate]
Same settings as the processed clips (MediaPipe Holistic 1 at 480p, extract_v2.py), so features are comparable.
Each pose file gets a sidecar pose_orig/<rid>.npz.json:
  rid, size, mtime, qhash (the original as probed), n_frames (decoded), header_frames (probe), frames_ok,
  person (share of frames with a person), jumps (frames where the shoulders jump > JUMP shoulder widths:
  the tracker moved to another person, or a cut in the file)
frames_ok = 0 when the decoded frame count differs from the header by more than 1 frame: frame numbers of pose,
preview and render could then disagree, so nothing in that file is accepted automatically.
--migrate copies pose files of the pilot (pose_raw/, which was keyed by file name and could collide) into the new
layout, using the source path stored inside each file, only when the stored path is unique and the frame count
matches the probe.
"""
import argparse, glob, json, os, shutil, sys, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import raw_common as rc
import extract_v2 as ev

JUMP = 0.6


class Args:
    mode = 'holistic1'; max_height = 480; out = rc.POSE


def init():
    ev.A = Args()


def work(rid):
    src = rc.path_of(rid)                            # E: camera original or G: copy; output is keyed by rid, not by path
    ev.out_path = lambda _src, _rid=rid: rc.pose_path(_rid)
    try:
        return rid, *ev.run(src)[1:]
    except BaseException as x:                       # SystemExit in a pool worker would kill it and hang the pool
        print(f'  POSE FAILED {rid}: {x}', flush=True)
        return rid, -1, 0.0


def sidecar(rid, led):
    z = np.load(rc.pose_path(rid))
    P = z['pose'][:, :, :2].astype(np.float32)
    asp = float(z['width']) / float(z['height'])
    c = (P[:, 11] + P[:, 12]) / 2 * [asp, 1]
    s = np.linalg.norm((P[:, 11] - P[:, 12]) * [asp, 1], axis=1)
    ok = ~np.isnan(c[:, 0])
    d = np.linalg.norm(np.diff(c, axis=0), axis=1) / np.maximum(s[1:], 1e-6)
    jumps = int(np.nansum(d > JUMP))
    n, hdr = int(z['n_frames']), int(led['nb_frames'] or 0)
    meta = dict(rid=rid, size=int(led['size']), mtime=int(led['mtime']), qhash=led['qhash'], n_frames=n,
                header_frames=hdr, frames_ok=int(hdr > 0 and abs(n - hdr) <= 1), person=round(float(ok.mean()), 3),
                jumps=jumps, mode=str(z['mode']), max_height=int(z['max_height']) if 'max_height' in z.files else 0,
                src=str(z['src']))
    json.dump(meta, open(rc.pose_path(rid) + '.json.tmp', 'w'))
    os.replace(rc.pose_path(rid) + '.json.tmp', rc.pose_path(rid) + '.json')
    return meta


def fresh(rid, led):
    p = rc.pose_path(rid) + '.json'
    if not os.path.exists(p) or not os.path.exists(rc.pose_path(rid)):
        return False
    m = json.load(open(p))
    return str(m['size']) == led['size'] and str(m['mtime']) == led['mtime']


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--school', required=True); ap.add_argument('--cats', default='')
    ap.add_argument('--workers', type=int, default=5); ap.add_argument('--migrate', action='store_true')
    a = ap.parse_args()
    rc.guard_readonly(); rc.guard_space()
    L = rc.load_ledger()
    cats = [c.zfill(2) for c in a.cats.split(',') if c]
    rows = [r for r in L.values() if r['school'] == a.school and r['use'] == '1' and (not cats or r['cat'] in cats)]
    if a.migrate:
        by_src = {}
        for f in glob.glob(f'{rc.H}/pose_raw/{a.school}/**/*.npz', recursive=True):
            src = str(np.load(f)['src'])
            by_src.setdefault(src, []).append(f)
        n = 0
        for r in rows:
            if r.get('src', 'G') != 'G':             # old pose was made from the G: copy; an E: source gets its own
                continue
            fs = by_src.get(rc.g_path(r['rid']), [])
            if len(fs) != 1 or fresh(r['rid'], r):
                continue
            z = np.load(fs[0])
            if str(z['mode']) != Args.mode or int(z['max_height']) != Args.max_height or abs(int(z['n_frames']) - int(r['nb_frames'] or 0)) > 1:
                continue
            os.makedirs(os.path.dirname(rc.pose_path(r['rid'])), exist_ok=True)
            shutil.copyfile(fs[0], rc.pose_path(r['rid']))
            sidecar(r['rid'], r); n += 1
        rc.log(f'migrated {n} pose files from pose_raw/')
    for r in rows:                                   # a pose file without a valid sidecar is redone
        if os.path.exists(rc.pose_path(r['rid'])) and not fresh(r['rid'], r):
            os.remove(rc.pose_path(r['rid']))
    todo = sorted(r['rid'] for r in rows if not fresh(r['rid'], r))
    rc.log(f'{a.school}: {len(rows)} files, {len(todo)} to extract')
    t0 = time.time(); bad = []
    with Pool(a.workers, initializer=init) as p:
        for i, (rid, T, dt) in enumerate(p.imap_unordered(work, todo), 1):
            rc.check_source(rid, L)                  # unchanged while it was read
            if T < 0:
                bad.append(rid); continue
            m = sidecar(rid, L[rid])
            if not m['frames_ok']:
                rc.log(f'  FRAME COUNT: {rid}: decoded {m["n_frames"]} vs header {m["header_frames"]}')
            if i % 10 == 0 or i == len(todo):
                rc.guard_space()
                el = time.time() - t0
                rc.log(f'{i}/{len(todo)} files, eta {(len(todo) - i) / (i / el) / 3600:.1f} h')
    if bad:
        rc.log('UNREADABLE:', *bad, sep='\n  ')
    rc.log('done')
