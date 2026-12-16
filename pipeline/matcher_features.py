"""Features for the learned pose matcher -> work/matcher/feats.npz

usage: matcher_features.py [--workers 2]
Exactly the current matcher's features (match_v2.feats88 + prep: both hands' position and finger shape, normalised
by the shoulders, active part only, resampled to 40 frames), plus the mirrored version (left/right handed), for
every usable Desktop clip (work/v2_clips.csv status 'use', 'unnamed', 'need_proc', 'placeholder'). Using the same
inputs means a comparison with the current matcher measures only the matching method.
Restartable: a clip already in the output is not recomputed. Runs at the lowest priority (matcher_common.be_polite).
"""
import argparse, csv, os, sys, time
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matcher_common as mc
import match_v2 as mv


def one(r):
    try:
        f = mv.load(r)
    except Exception as e:                                      # unreadable pose file: listed, not fatal
        return r['clip'], None, f'{type(e).__name__}: {e}'[:120]
    if f is None:
        return r['clip'], None, 'too few frames or no hands'
    return r['clip'], (f[0].astype(np.float16), f[1].astype(np.float16)), ''


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=2)
    a = ap.parse_args()
    mc.be_polite()
    os.makedirs(mc.OUT, exist_ok=True)
    rows = [r for r in csv.DictReader(open(f'{mc.H}/work/v2_clips.csv')) if r['status'] != 'dup']
    done = {}
    if os.path.exists(mc.FEATS):
        # read each array ONCE: z['X'] on an npz re-reads the whole array, and a row of it keeps that copy alive
        # (one copy per clip filled the 7.6 GB and crashed WSL on 2026-12-08)
        with np.load(mc.FEATS) as z:
            X, Xm, C = z['X'], z['Xm'], z['clips']
        done = {c: (X[i], Xm[i]) for i, c in enumerate(C)}
        if not mc.mem_ok(400):
            sys.exit(f'STOP: free memory below 400 MB after loading {mc.FEATS}; nothing changed')
    todo = [r for r in rows if r['clip'] not in done]
    print(f'{len(rows)} clips, {len(done)} done, {len(todo)} to do', flush=True)
    bad, t0 = [], time.time()
    with Pool(a.workers, initializer=mc.be_polite) as pool:
        for k, (c, f, why) in enumerate(pool.imap_unordered(one, todo, chunksize=50), 1):
            if f is None:
                bad.append((c, why))
            else:
                done[c] = f
            if k % 2000 == 0:
                print(f'progress {k}/{len(todo)} ({time.time() - t0:.0f} s, free {mc.mem_free_mb()} MB)', flush=True)
            if not mc.mem_ok(400):
                print('STOP: free memory below 400 MB; saved what is done, run again later', flush=True)
                pool.terminate(); break
    clips = sorted(done)
    tmp = mc.FEATS + '.tmp.npz'
    np.savez(tmp, clips=np.array(clips), X=np.stack([done[c][0] for c in clips]), Xm=np.stack([done[c][1] for c in clips]))
    os.replace(tmp, mc.FEATS)
    with open(f'{mc.OUT}/feats_skipped.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['clip', 'why']); w.writerows(bad)
    print(f'saved {len(clips)} clips -> {mc.FEATS}; skipped {len(bad)} (feats_skipped.csv); {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
