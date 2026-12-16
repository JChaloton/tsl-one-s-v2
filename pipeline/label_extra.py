"""Propose labels for the extra clips (un-renamed segments, Need processing, placeholder 9999).

usage: label_extra.py OUT.csv [--no-anchors] [--skip .2] [--bskip .02] [--repeat .25] [--junk .35] [--auto .3]
Needs: work/v2_extra_clips.csv + audit_v2/extra_dist/ (extra_dist.py), work/v2_labels.csv (finalize_v2.py).

Reference labels: the 'use' clips' final labels (keep / v1_link / auto); review clips are not used as references.
Cost of clip i as gloss g: log(S[i,g] / min S[i,:]), S = mean of the 3 nearest other-signer reference clips of g.

  segment      the pieces of one take (signer x category) in recording order (video number, piece number)
               are aligned to the category's gloss order with the same monotonic alignment as align_v2.py.
               No file-name prior. Leading/trailing glosses may be skipped for free (partial takes), and a
               skip at a video boundary is cheap (BSKIP per gloss: missing video numbers = glosses not cut).
  placeholder  the 9999 clips of one take, in suffix order, aligned the same way with cheap skips, with a
               bonus for glosses the signer has no clip of yet.
  named        Need processing clips / odd names: checked like a file name (prior on the name label).
  other        no usable name: review.
Duplicates: an extra clip whose distance to a same-signer clip is below DUP is marked as a copy of it
(and, with anchors on, gets a strong bonus for that clip's label).
V1 links (work/release_link.csv, confident only) override the proposal, as in finalize_v2.py.
Reviewer decisions (review/decisions.csv, pipeline/reviewed.py):
  - named clips the reviewer labelled (finalize_v2.py decision 'reviewed') are reference clips like keep/v1_link/auto
  - a reviewed extra clip is fixed in its take's alignment (every other gloss costs REVIEWED_COST; junk / several
    signs / split: every gloss does), so the pieces around it are placed relative to it
  - its final label is the reviewed one (decision 'reviewed'); if the alignment still disagrees (out of recording
    order) it goes back to review (review_flag 'not_honoured') unless the same label was chosen twice in a row.
    pre_review_decision = the automatic decision. A clip marked 'unsure' is never labelled automatically.
"""
import argparse, csv, collections, os
import numpy as np
import reviewed as rv

H = os.path.expanduser('~/tsl-one-s-v2')
REF_OK = ('keep', 'v1_link', 'auto', 'reviewed')
REVIEWED_COST = 5.0
K = 3; NOREF = 0.4; DUP = 0.06; PRIOR = 0.1; MISSING_BONUS = 0.15; ANCHOR = 1.0


def dp2(C, skips, P, forbid=None, free=True):
    """Monotonic alignment like align_v2.dp, with a per-clip skip penalty (skips[i] = cost per gloss skipped
    just before clip i) and, if free, no cost for glosses skipped before the first or after the last clip."""
    n, m = C.shape
    INF = 1e9
    rep, junk = P['repeat'], P['junk']
    best = np.full(m + 1, INF); best[0] = 0.0
    back = []; jidx = np.arange(m + 1)
    for i in range(n):
        skip = skips[i]
        c = np.full(m + 1, INF); c[1:] = C[i]; jc = junk
        if forbid is not None and forbid[0] == i:
            gi, mode = forbid[1], forbid[2]
            if mode == 'only':
                keep = c[gi + 1] if gi >= 0 else None
                c[:] = INF
                if gi >= 0:
                    c[gi + 1] = keep
                jc = junk if gi == -1 else INF
            elif gi >= 0:
                c[gi + 1] = INF
            else:
                jc = INF
        b = best.copy()
        if free:
            b0 = b[0]; b[0] = INF                                # start state handled separately (free skip)
        t = b - skip * jidx
        pm = np.minimum.accumulate(t)
        pa = np.zeros(m + 1, int); cur = 0
        for j in range(m + 1):
            if t[j] <= t[cur]:
                cur = j
            pa[j] = cur
        lower = np.full(m + 1, INF); lower[1:] = pm[:-1] + skip * (jidx[1:] - 1)
        lower_from = np.zeros(m + 1, int); lower_from[1:] = pa[:-1]
        if free and b0 < INF:
            better = b0 < lower; better[0] = False
            lower = np.where(better, b0, lower); lower_from = np.where(better, 0, lower_from)
        same = best + rep; same[0] = INF
        use_same = same < lower
        A = c + np.where(use_same, same, lower); A[0] = INF
        Jn = best + jc
        back.append((np.where(use_same, jidx, lower_from), A <= Jn))
        best = np.minimum(A, Jn)
    final = best.copy() if free else best + skips[-1] * (m - jidx)
    j = int(np.argmin(final)); total = float(final[j])
    out = [0] * n
    for i in range(n - 1, -1, -1):
        prevj, assigned = back[i]
        if assigned[j]:
            out[i] = j - 1; j = int(prevj[j])
        else:
            out[i] = -1
    return total, out


def align(C, skips, P):
    tot, a = dp2(C, skips, P)
    marg = []
    for k, g in enumerate(a):
        marg.append(dp2(C, skips, P, forbid=(k, g, 'not'))[0] - tot)
    return a, marg


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--no-anchors', action='store_true')
    ap.add_argument('--skip', type=float, default=0.2); ap.add_argument('--bskip', type=float, default=0.02)
    ap.add_argument('--repeat', type=float, default=0.25); ap.add_argument('--junk', type=float, default=0.35)
    ap.add_argument('--auto', type=float, default=0.3)
    a = ap.parse_args()
    P = dict(repeat=a.repeat, junk=a.junk)
    DEC, bad = rv.load()
    for c, why in bad:
        print(f'decision NOT USED {c}: {why}')
    lab = {r['clip']: r for r in csv.DictReader(open(f'{H}/work/v2_labels.csv'))}
    ex = {r['clip']: r for r in csv.DictReader(open(f'{H}/work/v2_extra_clips.csv'))}
    corr = {r['v1_clip']: r for r in csv.DictReader(open(f'{H}/release/label_updates.csv'))}
    link = {}
    for r in csv.DictReader(open(f'{H}/work/release_link.csv')):
        if r['dist'] and float(r['dist']) <= 1.0 and float(r['dist']) <= 0.6 * float(r['second_best_dist']):
            link[r['desktop_clip']] = r['release_clip']
    gname = {}
    for r in lab.values():
        gname[r['name_gid']] = r['name_gloss']
    out = []
    for f in sorted(os.listdir(f'{H}/audit_v2/extra_dist')):
        if not f.endswith('.npz') or '.tmp' in f:
            continue
        cat = f[4:6]
        z = np.load(f'{H}/audit_v2/extra_dist/{f}')
        Dr, Dx = z['Dr'], z['Dx']; xc = list(z['xclips']); rc = list(z['rclips'])
        glosses = sorted({lab[c]['name_gid'] for c in rc}); gpos = {g: i for i, g in enumerate(glosses)}
        rsig = np.array([lab[c]['signer'] for c in rc])
        rlab = np.array([gpos.get(lab[c]['final_gid'], -1) if lab[c]['decision'] in REF_OK else -1
                         for c in rc])
        xsig = np.array([ex[c]['signer'] for c in xc])
        # gloss scores against other signers' labelled references
        S = np.full((len(xc), len(glosses)), np.nan, np.float32)
        for gi in range(len(glosses)):
            mem = np.where(rlab == gi)[0]
            if not len(mem):
                continue
            sub = Dr[:, mem].copy(); sub[xsig[:, None] == rsig[mem][None, :]] = np.inf
            k = min(K, len(mem)); part = np.partition(sub, k - 1, axis=1)[:, :k]
            v = np.where(np.isinf(part), np.nan, part); cnt = (~np.isnan(v)).sum(1)
            with np.errstate(invalid='ignore'):
                S[:, gi] = np.where(cnt > 0, np.nansum(v, 1) / np.maximum(cnt, 1), np.nan)
        with np.errstate(invalid='ignore', divide='ignore'):
            C = np.log(S / np.nanmin(S, 1, keepdims=True))
        C = np.where(np.isnan(C), NOREF, C)
        top1 = np.argmin(C, 1)
        # duplicates: nearest same-signer clip (reference or extra)
        dup = {}
        for i, c in enumerate(xc):
            same_r = np.where(rsig == xsig[i])[0]
            cand = [(float(Dr[i, j]), rc[j]) for j in same_r]
            cand += [(float(Dx[i, j]), xc[j]) for j in range(len(xc)) if j != i and xsig[j] == xsig[i]]
            if cand:
                d, k2 = min(cand)
                dup[c] = (d, k2)
        Ca = C.copy()
        if not a.no_anchors:
            for i, c in enumerate(xc):
                d, k2 = dup.get(c, (9, ''))
                if d < DUP and k2 in lab and lab[k2]['decision'] in REF_OK and lab[k2]['final_gid'] in gpos:
                    Ca[i, gpos[lab[k2]['final_gid']]] -= ANCHOR
        prop = {}
        have_by_signer = collections.defaultdict(set)      # glosses the signer already has a named clip of
        for c in rc:
            have_by_signer[lab[c]['signer']].add(lab[c]['final_gid'] or lab[c]['name_gid'])
        # segment takes
        takes = collections.defaultdict(list)
        for i, c in enumerate(xc):
            e = ex[c]
            if e['kind'] in ('segment', 'placeholder'):
                takes[(e['kind'], e['signer'])].append(i)
        for (kind, s), idx in takes.items():
            if kind == 'segment':
                idx.sort(key=lambda i: (int(ex[xc[i]]['vid']), int(ex[xc[i]]['seg'])))
                skips = [a.bskip if k == 0 or ex[xc[idx[k]]]['vid'] != ex[xc[idx[k - 1]]]['vid'] else a.skip
                         for k in range(len(idx))]
                Ct = Ca[idx]
            else:
                idx.sort(key=lambda i: int(ex[xc[i]]['seg']))
                skips = [a.bskip] * len(idx)
                have = {lab[c]['final_gid'] if lab[c]['final_gid'] else lab[c]['name_gid'] for c in rc if lab[c]['signer'] == s}
                Ct = Ca[idx].copy()
                for gi, g in enumerate(glosses):
                    if g not in have:
                        Ct[:, gi] -= MISSING_BONUS
            Ct = Ct.copy()
            for k, i in enumerate(idx):                         # reviewed pieces are fixed points of the take
                dk = DEC.get(xc[i])
                g0 = rv.gloss_of(dk) if dk else None
                if g0 is None or (g0 and g0 not in gpos):
                    continue
                Ct[k, :] = REVIEWED_COST
                if g0:
                    Ct[k, gpos[g0]] = 0.0
            asg, marg = align(Ct, skips, P)
            for k, (i, g) in enumerate(zip(idx, asg)):
                prop[i] = (g, marg[k], k)
        for i, c in enumerate(xc):
            e = ex[c]
            if e['kind'] == 'named' and e['name_gid'] in gpos:
                n = gpos[e['name_gid']]; row = Ca[i].copy(); row[n] -= PRIOR
                g = int(np.argmin(row)); s2 = np.sort(row)
                prop[i] = (g, float(s2[1] - s2[0]), 0)
        for i, c in enumerate(xc):
            e = ex[c]
            g, m, k = prop.get(i, (None, 0.0, ''))
            d, k2 = dup.get(c, (9, ''))
            pg = (glosses[g] if g is not None and g >= 0 else ('junk' if g == -1 else ''))
            r = dict(clip=c, signer=e['signer'], cat=cat, kind=e['kind'], status=e['status'], order=k,
                     name_gid=e['name_gid'], proposed_gid=pg, proposed_gloss=gname.get(pg, ''), margin=round(m, 3),
                     top1_gid=glosses[top1[i]], cost_proposed=round(float(C[i, g]), 3) if g is not None and g >= 0 else '',
                     nearest_same_signer=k2, nearest_dist=round(d, 4), dup_of=k2 if d < DUP else '',
                     dup_label=(lab[k2]['final_gid'] if d < DUP and k2 in lab else ''),
                     signer_has_gloss=int(pg in have_by_signer.get(e['signer'], ())),
                     v1_release_clip=link.get(c, ''), final_gid='', decision='')
            rel = link.get(c)
            if rel:
                cr = corr.get(rel)
                if cr and cr['action'] in ('reject', 'review'):
                    r['decision'] = 'v1_reject'
                else:
                    r['decision'] = 'v1_link'
                    r['final_gid'] = cr['new_gloss_id'] if cr and cr['action'] == 'relabel' else rel.split('_')[2]
            elif e['kind'] == 'named' and pg == e['name_gid']:
                r['decision'] = 'keep'; r['final_gid'] = pg
            elif e['kind'] == 'segment' and pg not in ('', 'junk') and m >= a.auto:
                r['decision'] = 'auto'; r['final_gid'] = pg
            else:
                r['decision'] = 'review'
            r['pre_review_decision'] = r['decision']; r['review_flag'] = ''; r['reviewed'] = ''
            dk = DEC.get(c)
            if dk and dk['kind'] == 'unsure':                    # you were unsure: never labelled automatically
                r['reviewed'] = 'unsure'
                if r['decision'] in ('auto', 'keep'):
                    r['decision'] = 'review'; r['final_gid'] = ''
            elif dk and dk['kind'] != 'retaken':
                r['reviewed'] = dk['gid'] or dk['kind']
                if dk['kind'] != 'gid':
                    r['decision'] = 'reviewed'; r['final_gid'] = ''
                elif pg != dk['gid'] and e['kind'] in ('segment', 'placeholder') and dk['n_same'] < 2:
                    r['decision'] = 'review'; r['final_gid'] = ''; r['review_flag'] = 'not_honoured'
                else:
                    r['decision'] = 'reviewed'; r['final_gid'] = dk['gid']
            out.append(r)
    # clips with no features or no category
    seen = {r['clip'] for r in out}
    for c, e in ex.items():
        if c not in seen:
            out.append(dict(clip=c, signer=e['signer'], cat=e['cat'], kind=e['kind'], status=e['status'], name_gid=e['name_gid'],
                            decision='review'))
    out.sort(key=lambda r: r['clip'])
    with open(a.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]), restval=''); w.writeheader(); w.writerows(out)
    print(len(out), 'extra clips:', dict(collections.Counter((r['kind'], r['decision']) for r in out)))
    print('reviewer decisions applied:', sum(r['decision'] == 'reviewed' for r in out), '; sent back:',
          sum(r.get('review_flag') == 'not_honoured' for r in out))
