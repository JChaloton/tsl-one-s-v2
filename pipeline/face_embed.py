"""Face embeddings (InsightFace buffalo_l: RetinaFace detector + ArcFace recogniser), computed locally on the GPU.

usage: face_embed.py clips OUT.npz              all clips in work/v2_clips.csv (Desktop copy), 2 frames each
       face_embed.py videos LIST.txt OUT.npz    one video path per line (e.g. originals), N_RAW frames spread over each
Per sampled frame the largest detected face is embedded (512-d, unit length). Output npz:
    key (clip name or path), t (seconds), emb (n,512), det (detection score), size (face height in px)
Nothing is written next to the videos; embeddings stay in this project folder (private biometric data).
Run with the 'faces' conda env and LD_LIBRARY_PATH set to its site-packages/nvidia/*/lib folders.
"""
import csv, os, sys
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np

H = os.path.expanduser('~/tsl-one-s-v2')
N_RAW = 12


def frames(path, fracs):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out = []
    for f in fracs:
        i = min(int(f * n), n - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, im = cap.read()
        if ok:
            out.append((i / fps, im))
    cap.release()
    return out


def main():
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name='buffalo_l', allowed_modules=['detection', 'recognition'],
                       providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    app.prepare(ctx_id=0, det_size=(640, 640))
    mode = sys.argv[1]
    if mode == 'clips':
        out = sys.argv[2]
        rows = list(csv.DictReader(open(f'{H}/work/v2_clips.csv')))
        jobs = [(r['clip'], os.path.join(H, 'desktop_copy', r['src']), (0.4, 0.6)) for r in rows]
    else:
        out = sys.argv[3]
        paths = [l.strip() for l in open(sys.argv[2]) if l.strip()]
        jobs = [(p, p, tuple(np.linspace(0.04, 0.96, N_RAW))) for p in paths]
    # Work in chunks of CHUNK videos: frames are decoded at most one chunk ahead of the GPU (an unbounded
    # executor.map decoded far ahead of the face model and filled WSL's memory), and each chunk is saved,
    # so a stopped run resumes where it left off.
    part = out + '.parts'; os.makedirs(part, exist_ok=True)
    CHUNK = 100
    with ThreadPoolExecutor(3) as ex:
        for c0 in range(0, len(jobs), CHUNK):
            pf = os.path.join(part, f'{c0:06d}.npz')
            if os.path.exists(pf):
                continue
            K, T, E, D, S = [], [], [], [], []
            chunk = jobs[c0:c0 + CHUNK]
            for (key, _, _), fr in zip(chunk, ex.map(lambda x: frames(x[1], x[2]), chunk)):
                for t, im in fr:
                    fs = app.get(im)
                    if not fs:
                        continue
                    f = max(fs, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                    K.append(key); T.append(t); E.append(f.normed_embedding.astype(np.float16))
                    D.append(float(f.det_score)); S.append(float(f.bbox[3] - f.bbox[1]))
            np.savez_compressed(pf + '.tmp.npz', key=np.array(K), t=np.array(T), emb=np.array(E).reshape(-1, 512),
                                det=np.array(D), size=np.array(S))
            os.replace(pf + '.tmp.npz', pf)
            print(f'{min(c0 + CHUNK, len(jobs))}/{len(jobs)} videos', flush=True)
    P = [np.load(os.path.join(part, f)) for f in sorted(os.listdir(part)) if f.endswith('.npz') and '.tmp' not in f]
    np.savez_compressed(out, **{k: np.concatenate([p[k] for p in P]) for k in ('key', 't', 'emb', 'det', 'size')})
    print(f'done: {len(jobs)} videos, {sum(len(p["key"]) for p in P)} faces -> {out}', flush=True)

if __name__ == '__main__':
    main()
