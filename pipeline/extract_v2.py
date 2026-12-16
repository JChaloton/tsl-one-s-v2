"""V2 pose extraction: run once per clip, keep full landmarks, reuse everywhere.

usage: extract_v2.py LIST_OR_DIR OUT_DIR [--workers 5] [--mode holistic1|holistic0|posehands]

Input: a directory (searched recursively for .mp4/.mov) or a text file with one video path per line.
Output: OUT_DIR/<signer>/<clip>.npz with
    pose  (T,33,4)  x,y,z,visibility   (image-normalised; NaN when no person)
    lh,rh (T,21,3)  x,y,z              (NaN when the hand is not detected)
    fps, width, height, n_frames, src (path), mode
Clips already done are skipped, so the job can be stopped and restarted.
Never writes next to the source videos.
"""
import argparse, glob, os, sys, time
import numpy as np
from multiprocessing import Pool

A = None


def out_path(src):
    stem = os.path.splitext(os.path.basename(src))[0]
    signer = stem.split('_')[0] if stem[:2].isdigit() else 'other'
    return os.path.join(A.out, signer, stem + '.npz')


def lm(arr, n, d):
    if arr is None:
        return np.full((n, d), np.nan, np.float32)
    if d == 4:
        return np.array([[p.x, p.y, p.z, p.visibility] for p in arr.landmark], np.float32)
    return np.array([[p.x, p.y, p.z] for p in arr.landmark], np.float32)


def run(src):
    import cv2, mediapipe as mp
    out = out_path(src)
    if os.path.exists(out):
        return src, 0, 0.0
    os.makedirs(os.path.dirname(out), exist_ok=True)
    t0 = time.time()
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS); w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    P, L, R = [], [], []
    def frames():
        while True:
            ok, fr = cap.read()
            if not ok:
                return
            if A.max_height and fr.shape[0] > A.max_height:
                fr = cv2.resize(fr, (round(fr.shape[1] * A.max_height / fr.shape[0]), A.max_height), interpolation=cv2.INTER_AREA)
            yield cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
    if A.mode.startswith('holistic'):
        det = mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=int(A.mode[-1]))
        for rgb in frames():
            r = det.process(rgb)
            P.append(lm(r.pose_landmarks, 33, 4)); L.append(lm(r.left_hand_landmarks, 21, 3)); R.append(lm(r.right_hand_landmarks, 21, 3))
        det.close()
    else:  # separate Pose + Hands (no face mesh); hands assigned left/right by MediaPipe handedness
        pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1)
        hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2, model_complexity=1)
        for rgb in frames():
            rp = pose.process(rgb); rh = hands.process(rgb)
            l = r_ = None
            for hl, hd in zip(rh.multi_hand_landmarks or [], rh.multi_handedness or []):
                # MediaPipe Hands labels assume a mirrored image; Holistic's left_hand = person's left = 'Right' label here
                if hd.classification[0].label == 'Right':
                    l = hl
                else:
                    r_ = hl
            P.append(lm(rp.pose_landmarks, 33, 4)); L.append(lm(l, 21, 3)); R.append(lm(r_, 21, 3))
        pose.close(); hands.close()
    cap.release()
    T = len(P)
    if T == 0:
        return src, -1, time.time() - t0
    tmp = out[:-4] + '.tmp.npz'
    np.savez_compressed(tmp, pose=np.stack(P).astype(np.float16), lh=np.stack(L).astype(np.float16),
                        rh=np.stack(R).astype(np.float16), fps=fps, width=w, height=h, n_frames=T, src=src, mode=A.mode, max_height=A.max_height)
    os.replace(tmp, out)
    return src, T, time.time() - t0


def init(a):
    global A
    A = a


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('src'); ap.add_argument('out')
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--mode', default='holistic1', choices=['holistic1', 'holistic0', 'posehands'])
    ap.add_argument('--max-height', type=int, default=0, help='downscale frames taller than this before detection (0 = off); '
                    'landmarks are image-normalised, so coordinates stay comparable')
    a = ap.parse_args(); A = a
    if os.path.isdir(a.src):
        files = sorted(f for f in glob.glob(os.path.join(a.src, '**', '*'), recursive=True)
                       if f.lower().endswith(('.mp4', '.mov')))
    else:
        files = [l.strip() for l in open(a.src) if l.strip()]
    todo = [f for f in files if not os.path.exists(out_path(f))]
    print(f'{len(files)} videos, {len(todo)} to do, mode={a.mode}, workers={a.workers}', flush=True)
    t0 = time.time(); frames = 0; bad = []
    with Pool(a.workers, initializer=init, initargs=(a,)) as p:
        for i, (f, T, dt) in enumerate(p.imap_unordered(run, todo, chunksize=2), 1):
            if T < 0:
                bad.append(f)
            frames += max(T, 0)
            if i % 50 == 0 or i == len(todo):
                el = time.time() - t0
                print(f'{i}/{len(todo)} clips, {frames/el:.1f} frames/s, {i/el*60:.1f} clips/min, '
                      f'eta {(len(todo)-i)/(i/el)/3600:.1f} h', flush=True)
    if bad:
        print('UNREADABLE:', *bad, sep='\n  ')
    print('done', flush=True)
