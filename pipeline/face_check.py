"""Check signer IDs by face (uses face_embed.py output). Everything stays local.

usage: face_check.py clips                      -> work/faces/clip_signer_check.csv, signer_similarity.csv
       face_check.py videos FACES.npz OUT.csv   -> which signer is in each original video
Each clip's face = mean of its frame embeddings. Each signer's reference face = mean of their clips, rebuilt
twice keeping only clips close to it (so a few wrong clips do not spoil it). A clip is flagged when another
signer's reference is clearly closer than its own, or when it is far from every reference.
"""
import csv, os, sys, collections
import numpy as np

H = os.path.expanduser('~/tsl-one-s-v2')
F = f'{H}/work/faces'
MARGIN, FAR = 0.08, 0.30


def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)


def per_key(npz, min_det=0.6):
    z = np.load(npz)
    ok = z['det'] >= min_det
    g = collections.defaultdict(list)
    for k, e in zip(z['key'][ok], z['emb'][ok].astype(np.float32)):
        g[str(k)].append(e)
    return {k: unit(np.mean(v, 0)) for k, v in g.items()}, g


def references():
    emb, _ = per_key(f'{F}/clips.npz')
    signer = {r['clip']: r['signer'] for r in csv.DictReader(open(f'{H}/work/v2_clips.csv'))}
    by = collections.defaultdict(list)
    for k, e in emb.items():
        if signer.get(k, '').isdigit():
            by[signer[k]].append(k)
    ref = {}
    for s, ks in by.items():
        X = np.stack([emb[k] for k in ks])
        c = unit(X.mean(0))
        for _ in range(2):
            keep = X @ c > 0.4
            if keep.sum() >= 5:
                c = unit(X[keep].mean(0))
        ref[s] = c
    return emb, signer, ref


def clips():
    emb, signer, ref = references()
    S = sorted(ref); R = np.stack([ref[s] for s in S])
    rows = []
    for k, e in sorted(emb.items()):
        s = signer.get(k, '')
        if s not in ref:
            continue
        sim = R @ e
        o = sim.copy(); o[S.index(s)] = -1
        b = int(np.argmax(o)); own = float(sim[S.index(s)])
        flag = 'other signer closer' if sim[b] > own + MARGIN else ('far from every signer' if sim.max() < FAR else '')
        rows.append(dict(clip=k, signer=s, own_sim=round(own, 3), best_other=S[b], other_sim=round(float(sim[b]), 3), flag=flag))
    with open(f'{F}/clip_signer_check.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    M = R @ R.T
    with open(f'{F}/signer_similarity.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow([''] + S)
        for i, s in enumerate(S):
            w.writerow([s] + [round(float(x), 2) for x in M[i]])
    n = collections.Counter(r['flag'] or 'ok' for r in rows)
    print(f'{len(rows)} clips with a face: {dict(n)}')
    print('flagged per signer:', dict(collections.Counter((r['signer'], r['flag']) for r in rows if r['flag'])))
    np.fill_diagonal(M, -1)
    i, j = np.unravel_index(np.argmax(M), M.shape)
    print(f'most similar pair of signers: {S[i]} & {S[j]} ({M[i, j]:.2f}); typical same-person clip similarity '
          f'{np.median([r["own_sim"] for r in rows]):.2f}')
    np.savez(f'{F}/signer_refs.npz', signers=np.array(S), refs=R)


def videos(npz, out):
    z = np.load(f'{F}/signer_refs.npz'); S = list(z['signers']); R = z['refs']
    _, g = per_key(npz)
    rows = []
    for k, es in sorted(g.items()):
        sim = unit(np.stack(es)) @ R.T                    # frames x signers
        votes = collections.Counter(S[i] for i in sim.argmax(1))
        best, n = votes.most_common(1)[0]
        m = sim.mean(0); order = np.argsort(-m)
        rows.append(dict(video=k, signer=best, frames_agree=f'{n}/{len(es)}', sim=round(float(m[order[0]]), 3),
                         second=S[order[1]], second_sim=round(float(m[order[1]]), 3)))
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(os.path.basename(r['video']), r['signer'], r['frames_agree'], r['sim'], '| next', r['second'], r['second_sim'])


if __name__ == '__main__':
    clips() if sys.argv[1] == 'clips' else videos(sys.argv[2], sys.argv[3])
