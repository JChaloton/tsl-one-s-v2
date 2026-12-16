"""Step 3: find where every existing clip of a school sits in the original recordings (by pose).

usage: raw_place.py SCHOOL
Existing clips: every Desktop clip of the school's signers (any status: named, unnamed pieces, placeholders,
Need processing, duplicates) and every V1 release clip that has no Desktop source (some signers and a
few others; their pose features are in pose_v1/).
A clip and its original are the same footage (cropped and re-encoded), so the clip's pose is slid along the
originals. Desktop clips use upper-body points (nose, shoulders, elbows, wrists); release clips only the wrists and
hand roots (that is what their stored features hold). All are centred on the shoulders and scaled by shoulder
width, in pixel aspect, so cropping does not matter. A fast FFT pass finds candidate places; the best few are
re-scored exactly (missing points ignored, >= 60% valid frames needed).
The clip's own category folder is searched first; if the result is not clear, every file of the school is searched.

Output work/raw/place/<school>.csv:
  clip, source (desktop/release), signer, cat, label, label_status (confirmed / in review / v1 name), n_frames,
  rid, start_f, end_f, dist, second_dist, second_rid, clear (dist < CLEAR x second_dist and dist < MAXD),
  scope (cat/school), same_place (other clips placed at >= 50% overlap in the same file: the same footage twice)
A clip that is not clear is never used to confirm a label or a signer.
"""
import collections, csv, glob, json, os, sys
import numpy as np
from scipy.signal import fftconvolve
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import raw_common as rc

H = rc.H
UPPER = [0, 11, 12, 13, 14, 15, 16]
CLEAR, MAXD = 0.5, 0.35
SCHOOL_DIR = {'Sot_Prachinburi': '10022025_Sot_Prachinburi_720p', 'Sot_Nakhonsri': '24022025_Sot_Nakhonsri_720p',
              'Sot_Chon': '13.01.2025_Sot_Chon_720p', 'Sot_Songkhla': '26022025_Sot_Songkhla_720p',
              'Sot_Chaiyaphum': '06-07.02.2025_Sot_Chaiyaphum_720p', 'Sot_Khon_Kaen': '21012025_Sot_Khon_Kaen_Converted',
              'Setsatian': '15.01.2025_Setsatian'}
# signers known only from the V1 release (no processed clips) and their school folder; kept out of the repository
_P = f'{H}/private/release_only_school.json'            # {signer: school folder}
RELEASE_ONLY_SCHOOL = json.load(open(_P)) if os.path.exists(_P) else {}


def norm_pts(P, asp):
    P = P.astype(np.float32).copy(); P[..., 0] *= asp
    c = (P[:, 11] + P[:, 12]) / 2
    s = np.linalg.norm(P[:, 11] - P[:, 12], axis=1)[:, None, None] + 1e-6
    return (P - c[:, None]) / s


def raw_feats(npz):
    z = np.load(npz)
    asp = float(z['width']) / float(z['height'])
    P = norm_pts(z['pose'][:, :, :2], asp)
    up = P[:, UPPER].reshape(len(P), -1)
    L = z['lh'][:, 0, :2].astype(np.float32).copy(); R = z['rh'][:, 0, :2].astype(np.float32).copy()
    Pr = z['pose'][:, :, :2].astype(np.float32).copy()
    c = (Pr[:, 11] + Pr[:, 12]) / 2; s = np.linalg.norm((Pr[:, 11] - Pr[:, 12]) * [asp, 1], axis=1)[:, None] + 1e-6
    hn = lambda a: ((a - c) * [asp, 1]) / s
    wr = np.concatenate([P[:, 15], P[:, 16], hn(L), hn(R)], 1)            # same columns as release features
    return up, wr, float(z['fps']) or 30.0


def clip_feats_desktop(npz):
    z = np.load(npz)
    P = norm_pts(z['pose'][:, :, :2], float(z['width']) / float(z['height']))
    return P[:, UPPER].reshape(len(P), -1), float(z['fps']) or 30.0


def clip_feats_release(npy):
    f = np.load(npy).astype(np.float32)                     # feats88: lh 21x2, rh 21x2, wrists 2x2 (normalised)
    return np.concatenate([f[:, 84:86], f[:, 86:88], f[:, 0:2], f[:, 42:44]], 1), None


def fill(a):
    a = a.copy()
    for j in range(a.shape[1]):
        v = a[:, j]; ok = np.isfinite(v)
        if ok.sum() == 0:
            a[:, j] = 0
        elif not ok.all():
            a[:, j] = np.interp(np.arange(len(v)), np.where(ok)[0], v[ok])
    return a


def resample(f, fps_from, fps_to):
    if not fps_from or abs(fps_from - fps_to) < 0.5:
        return f
    n = max(2, int(round(len(f) * fps_to / fps_from)))
    idx = np.linspace(0, len(f) - 1, n)
    g = fill(f)
    out = np.stack([np.interp(idx, np.arange(len(f)), g[:, j]) for j in range(f.shape[1])], 1)
    bad = np.interp(idx, np.arange(len(f)), np.isnan(f).any(1).astype(float)) > 0.5
    out[bad] = np.nan
    return out


def fast_msd(q, X):
    """mean squared distance of q (L,d) to every window of X (N,d), NaNs filled (screening only)."""
    L = len(q)
    if len(X) < L:
        return np.array([])
    qf, Xf = fill(q), fill(X)
    xx = np.convolve((Xf ** 2).sum(1), np.ones(L), 'valid')
    qx = sum(fftconvolve(Xf[:, j], qf[::-1, j], 'valid') for j in range(q.shape[1]))
    return (xx + (qf ** 2).sum() - 2 * qx) / (L * q.shape[1])


def exact(q, X, k):
    W = X[k:k + len(q)]
    d2 = (W - q) ** 2
    ok = ~np.isnan(d2).any(1)
    if ok.sum() < 0.6 * len(q):
        return np.inf
    return float(np.sqrt(d2[ok].sum(1)).mean() / np.sqrt(q.shape[1] / 2))   # per point, comparable across feature sets


def place(q, files, n_cand=3):
    """-> sorted [(dist, rid, k)] with candidates at least len(q)/2 apart within a file."""
    res = []
    for rid, X in files:
        m = fast_msd(q, X)
        if not len(m):
            continue
        order = np.argsort(m)
        took = []
        for k in order:
            if any(abs(k - t) < len(q) // 2 for t in took):
                continue
            took.append(int(k))
            if len(took) >= n_cand:
                break
        res += [(exact(q, X, k), rid, k) for k in took]
    res.sort()
    return res


def labels():
    lab = {r['clip']: r for r in csv.DictReader(open(f'{H}/work/v2_labels.csv'))}
    ext = {r['clip']: r for r in csv.DictReader(open(f'{H}/work/v2_extra_labels.csv'))}
    out = {}
    for c, r in list(lab.items()) + list(ext.items()):
        if r.get('final_gid'):
            out[c] = (r['final_gid'], 'confirmed' if r['decision'] in ('keep', 'v1_link', 'auto', 'reviewed') else r['decision'])
        else:
            out[c] = (r.get('proposed_gid') or r.get('name_gid', ''), 'in review')
    return out


if __name__ == '__main__':
    school = sys.argv[1]
    L = rc.load_ledger()
    rows = [r for r in L.values() if r['school'] == school and r['use'] == '1']
    files_by_cat = collections.defaultdict(list); allf = []
    meta = {}
    for r in rows:
        p = rc.pose_path(r['rid'])
        if not os.path.exists(p + '.json'):
            continue
        m = json.load(open(p + '.json'))
        if str(m['size']) != r['size'] or str(m['mtime']) != r['mtime']:
            continue
        up, wr, fps = raw_feats(p)
        meta[r['rid']] = dict(fps=fps, up=up, wr=wr)
        files_by_cat[r['cat']].append(r['rid']); allf.append(r['rid'])
    rc.log(f'{school}: {len(allf)} originals with pose')
    lab = labels()
    clips = [r for r in csv.DictReader(open(f'{H}/work/v2_clips.csv')) if SCHOOL_DIR.get(r['src'].split('/')[0]) == school]
    todo = []
    for r in clips:
        if not r['npz']:
            continue
        p = r['clip'].split('_')
        cat = r['cat'] or (p[1] if len(p) > 1 else '')
        g, st = lab.get(r['clip'], (r['gid'], 'v1 name'))
        todo.append(dict(clip=r['clip'], source='desktop', signer=r['signer'], cat=cat, label=g, label_status=st,
                         feat=os.path.join(H, r['npz'])))
    linked = {r['release_clip'] for r in csv.DictReader(open(f'{H}/work/release_link.csv')) if r['desktop_clip']}
    v11 = {r['v1_clip']: r['new_gloss_id'] for r in csv.DictReader(open(f'{H}/release/label_updates.csv'))
           if r['action'] == 'relabel' and r['new_gloss_id']}
    signer_school = dict(RELEASE_ONLY_SCHOOL)
    for r in csv.DictReader(open(f'{H}/work/v2_clips.csv')):
        if SCHOOL_DIR.get(r['src'].split('/')[0]):
            signer_school.setdefault(r['signer'], SCHOOL_DIR[r['src'].split('/')[0]])
    for f in sorted(glob.glob(f'{H}/pose_v1/*.npy')):
        c = os.path.basename(f)[:-4]; s, cat, g = c.split('_')[:3]
        if c in linked or signer_school.get(s) != school:
            continue
        todo.append(dict(clip=c, source='release', signer=s, cat=cat, label=v11.get(c, g), label_status='v1 name', feat=f))
    skipped = [t for t in todo if not files_by_cat.get(t['cat'])]
    todo = [t for t in todo if files_by_cat.get(t['cat'])]       # categories whose originals have no pose yet: later
    rc.log(f'{len(todo)} clips to place ({sum(t["source"] == "release" for t in todo)} release-only); '
           f'{len(skipped)} skipped (their category has no processed originals yet)')
    out = []
    for i, t in enumerate(todo, 1):
        if t['source'] == 'desktop':
            q, cfps = clip_feats_desktop(t['feat']); key = 'up'
        else:
            q, cfps = clip_feats_release(t['feat']); key = 'wr'
        res = []
        for scope, fl in (('cat', files_by_cat.get(t['cat'], [])), ('school', allf)):
            fl2 = [(rid, meta[rid][key]) for rid in fl]
            # release features carry no fps: the release clips kept the original frame rate
            res = []
            for rid, X in fl2:
                qq = resample(q, cfps, meta[rid]['fps']) if cfps else q
                res += [(d, rid, k, len(qq)) for d, rid_, k in place(qq, [(rid, X)])]
            res.sort()
            if res and len(res) > 1 and res[0][0] < CLEAR * res[1][0] and res[0][0] < MAXD:
                break
        if not res:
            out.append(dict(clip=t['clip'], source=t['source'], signer=t['signer'], cat=t['cat'], label=t['label'],
                            label_status=t['label_status'], n_frames=len(q), rid='', start_f='', end_f='', dist='',
                            second_dist='', second_rid='', clear=0, scope='none', same_place=''))
            continue
        d0, rid, k, Lq = res[0]
        sec = next((x for x in res[1:] if x[1] != rid or abs(x[2] - k) >= Lq // 2), None)
        out.append(dict(clip=t['clip'], source=t['source'], signer=t['signer'], cat=t['cat'], label=t['label'],
                        label_status=t['label_status'], n_frames=Lq, rid=rid, start_f=int(k), end_f=int(k + Lq),
                        dist=round(d0, 4), second_dist=round(sec[0], 4) if sec else '', second_rid=sec[1] if sec else '',
                        clear=int(bool(sec) and d0 < CLEAR * sec[0] and d0 < MAXD), scope=scope, same_place=''))
        if i % 200 == 0:
            rc.log(f'  {i}/{len(todo)} placed')
    # the same footage under two names: two clear placements overlapping >= 50% of the shorter one
    byrid = collections.defaultdict(list)
    for o in out:
        if o['clear']:
            byrid[o['rid']].append(o)
    for rid, os_ in byrid.items():
        os_.sort(key=lambda o: o['start_f'])
        for a_ in range(len(os_)):
            for b_ in range(a_ + 1, len(os_)):
                x, y = os_[a_], os_[b_]
                if y['start_f'] >= x['end_f']:
                    break
                ov = min(x['end_f'], y['end_f']) - max(x['start_f'], y['start_f'])
                if ov >= 0.5 * min(x['n_frames'], y['n_frames']) and x['clip'] != y['clip']:
                    x['same_place'] = '|'.join(filter(None, [x['same_place'], y['clip']]))
                    y['same_place'] = '|'.join(filter(None, [y['same_place'], x['clip']]))
    rc.write_csv(f'{rc.W}/place/{school}.csv', out)
    n = len(out); cl = sum(o['clear'] for o in out)
    rc.log(f'{school}: {n} clips, {cl} placed clearly, {sum(o["scope"] == "school" for o in out)} needed the whole school, '
           f'{sum(1 for o in out if o["same_place"])} share their place with another clip')
