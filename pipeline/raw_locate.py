"""Find where each existing (hand-cut) Desktop clip sits inside the original recordings, by pose.

usage: raw_locate.py SCHOOL CAT_FOLDER:CAT_ID:SIGNERS [...] OUT.csv
  e.g. raw_locate.py 13.01.2025_Sot_Chon_720p 25_Sports:25:SIGNERS 8_RelativeFamilyFriends:08:SIGNERS work/pilot/locate.csv
The clip and the original are the same footage (the clip is cropped and re-encoded), so the clip's pose sequence
is slid along every original of that category and the best position is kept. Features are crop-invariant: upper-body
pose points (nose, shoulders, elbows, wrists) centred on the shoulder midpoint and scaled by shoulder width, in
pixel aspect. Clip and original are compared on the same time base (frames are resampled when the fps differs).
Output: clip, signer, cat, label (current best label), raw_file, start_s, end_s, start_f, end_f, dist, second_dist, raw_fps
"""
import csv, glob, os, sys
import numpy as np

H = os.path.expanduser('~/tsl-one-s-v2')
PTS = [0, 11, 12, 13, 14, 15, 16]


def upper(npz):
    z = np.load(npz)
    asp = float(z['width']) / float(z['height'])
    P = z['pose'][:, :, :2].astype(np.float32)
    P[..., 0] *= asp
    c = (P[:, 11] + P[:, 12]) / 2
    s = np.linalg.norm(P[:, 11] - P[:, 12], axis=1)[:, None, None] + 1e-6
    f = ((P[:, PTS] - c[:, None]) / s).reshape(len(P), -1)
    return f, float(z['fps']) or 30.0


def resample(f, fps_from, fps_to):
    if abs(fps_from - fps_to) < 0.5:
        return f
    n = int(round(len(f) * fps_to / fps_from))
    idx = np.linspace(0, len(f) - 1, max(n, 2))
    return np.stack([np.interp(idx, np.arange(len(f)), np.nan_to_num(f[:, j], nan=np.nanmean(f[:, j]))) for j in range(f.shape[1])], 1)


def slide(q, X):
    """mean per-frame distance of q (L,d) against every window of X (N,d); NaN frames ignored."""
    L = len(q)
    if len(X) < L:
        return np.array([np.inf])
    W = np.lib.stride_tricks.sliding_window_view(X, (L, X.shape[1]))[:, 0]      # (N-L+1, L, d)
    d = np.sqrt(((W - q[None]) ** 2).sum(-1))                                    # (N-L+1, L)
    ok = ~np.isnan(d)
    cnt = ok.sum(1)
    return np.where(cnt >= 0.6 * L, np.nansum(d, 1) / np.maximum(cnt, 1), np.inf)


if __name__ == '__main__':
    school = sys.argv[1]; specs = sys.argv[2:-1]; out = sys.argv[-1]
    lab = {r['clip']: r for r in csv.DictReader(open(f'{H}/work/v2_labels.csv'))}
    clips = {r['clip']: r for r in csv.DictReader(open(f'{H}/work/v2_clips.csv'))}
    rows = []
    for spec in specs:
        folder, cid, signers = spec.split(':'); signers = signers.split(',')
        raws = []
        for f in sorted(glob.glob(f'{H}/pose_raw/{school}/*/*.npz')):
            src = str(np.load(f)['src'])
            if f'/{folder}/' in src:
                X, fps = upper(f); raws.append((os.path.basename(src), X, fps))
        for c, r in sorted(clips.items()):
            if r['status'] != 'use' or r['cat'] != cid or r['signer'] not in signers:
                continue
            q, cfps = upper(os.path.join(H, r['npz']))
            best = []
            for name, X, fps in raws:
                qq = resample(q, cfps, fps)
                d = slide(qq, X)
                k = int(np.argmin(d))
                best.append((float(d[k]), name, k, len(qq), fps))
            best.sort()
            d0, name, k, L, fps = best[0]
            L_ = lab.get(c, {})
            rows.append(dict(clip=c, signer=r['signer'], cat=cid, label=L_.get('final_gid') or L_.get('name_gid', ''),
                             decision=L_.get('decision', ''), raw_file=name, start_s=round(k / fps, 2), end_s=round((k + L) / fps, 2),
                             start_f=k, end_f=k + L, dist=round(d0, 4), second_dist=round(best[1][0], 4) if len(best) > 1 else '',
                             raw_fps=fps))
        print(spec, 'clips located:', sum(1 for x in rows if x['cat'] == cid), flush=True)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    d = np.array([x['dist'] for x in rows]); d2 = np.array([float(x['second_dist'] or 9) for x in rows])
    print(f'{len(rows)} clips; dist median {np.median(d):.3f}, 90% {np.percentile(d, 90):.3f}; '
          f'clear (dist < 0.5 x second best) {(d < 0.5 * d2).sum()}')
