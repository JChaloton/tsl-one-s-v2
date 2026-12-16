"""Take-by-take alignment relabeller for V2 clips.

The clips of one take (signer x category) are in recording order (sorted by their file-name gloss ID and
suffix), and the category's glosses have a known prompt order. A monotonic alignment assigns each clip to a
gloss, allowing:
  - a skipped gloss          (penalty SKIP per gloss)    signer missed a gloss / it was not cut out
  - a repeated gloss         (penalty REPEAT)            extra take
  - a junk clip              (penalty JUNK)              fragment, merged signs, false start
The cost of assigning clip i to gloss g comes from the other signers: log(S[i,g] / min_g S[i,:]), where
S[i,g] = mean of the K smallest DTW distances from clip i to other signers' clips of g (pairwise_v2.py).
The file-name label gets a small bonus (PRIOR), so a label is only changed when the evidence agrees along the take.
Iterated: after each round the proposed labels become the reference labels for the next round.

Confidence ('margin'): extra cost of the best alignment that does NOT give the clip its proposed label.

Retakes (work/v2_retakes.csv, retakes.py): a sign recorded again as a single clip because the first take was the
wrong sign. A retake is not a slot of its own in the take: it is taken out of the sequence and tied to its first
take, which keeps the slot. The slot is scored with the last retake's row (the first take was the wrong sign, so it
does not vote), and the first take is not used as a reference for other signers. Every clip of the group gets the
slot's gloss. Without this, a retake takes the next slot and every later clip of the take shifts by one.
 Extra columns: retake_of, retaken_by (the last retake), retake_rank (rank of the slot's
gloss in the retake's own matcher scores; 1 = best match; the check that the retake really is that sign).
match_rank (every clip): rank of the proposed gloss in the clip's own matcher scores (for a first take with a
retake: its own row, not the retake's).

Reviewer decisions (review/decisions.csv via reviewed.py; default on, --no-decisions = the old behaviour):
a reviewed gloss is a fixed point (anchor) of its take and a fixed reference for the other signers; junk / several
signs / split are anchored as junk and are never references. In a retake group only the retake's decision fixes the
slot (the first take is the wrong sign); different glosses for first take and retake -> no anchor, no reference
('retake_conflict'). Anchors out of recording order: the longest in-order set is kept, the rest are taken out of the
sequence with their own label ('out_of_order'). Extra columns: reviewed, anchor, proposed_no_review (the proposal
without any decisions; finalize_v2.py uses it). Without decisions the output equals the old one (checked 2026-12-06).

usage: align_v2.py PAIRWISE_DIR OUT.csv [--cats ..] [--rounds 3] [--skip ..] [--repeat ..] [--junk ..] [--prior ..]
                   [--retakes work/v2_retakes.csv | --no-retakes] [--decisions review/decisions.csv | --no-decisions]
"""
import argparse, csv, glob, os, collections
import numpy as np

K = 3
NOREF = 0.4          # cost for a gloss no other signer has a clip of
ANCHOR_MARGIN = 99.0    # margin written for a reviewed (anchored) clip (real margins stay far below it)


def suffix(c):
    p = c.split('_')
    return int(p[3]) if len(p) > 3 and p[3].isdigit() else 0


def gloss_scores(D, signer, lab, glosses):
    """S[i, g] = mean K smallest distances from clip i to other signers' clips labelled g (junk = -1 excluded)."""
    n = len(D); S = np.full((n, len(glosses)), np.nan, np.float32)
    for gi, g in enumerate(glosses):
        mem = np.where(lab == gi)[0]
        if len(mem) == 0:
            continue
        sub = D[:, mem].copy()
        sub[signer[:, None] == signer[mem][None, :]] = np.inf
        k = min(K, len(mem))
        part = np.partition(sub, k - 1, axis=1)[:, :k]
        with np.errstate(invalid='ignore'):
            v = np.where(np.isinf(part), np.nan, part)
            cnt = (~np.isnan(v)).sum(1)
            S[:, gi] = np.where(cnt > 0, np.nansum(v, 1) / np.maximum(cnt, 1), np.nan)
    return S


def costs(S):
    with np.errstate(invalid='ignore', divide='ignore'):
        C = np.log(S / np.nanmin(S, 1, keepdims=True))
    return np.where(np.isnan(C), NOREF, C)


def dp(C, P, forbid=None, fixed=None):
    """C: (n, m) assignment costs. P: penalties. forbid: (i, gi_or_-1, mode) constraint
    mode 'only' -> clip i must take gloss gi; mode 'not' -> clip i may not take gi (gi=-1 means junk).
    fixed: {i: gi_or_-1} reviewed anchors, each an 'only' constraint (forbid wins on the same clip).
    Returns total cost and the assignment (gloss index or -1 for junk)."""
    n, m = C.shape
    INF = 1e9
    skip, rep, junk = P['skip'], P['repeat'], P['junk']
    cons = {i: (g, 'only') for i, g in (fixed or {}).items()}
    if forbid is not None:
        cons[forbid[0]] = (forbid[1], forbid[2])
    best = np.full(m + 1, INF); best[0] = 0.0                  # position j = last used gloss (1..m), 0 = none
    back = []
    jidx = np.arange(m + 1)
    for i in range(n):
        c = np.full(m + 1, INF); c[1:] = C[i]
        jc = junk
        if i in cons:
            gi, mode = cons[i]
            if mode == 'only':
                keep = c[gi + 1] if gi >= 0 else None
                c[:] = INF
                if gi >= 0:
                    c[gi + 1] = keep
                jc = junk if gi == -1 else INF
            else:
                if gi >= 0:
                    c[gi + 1] = INF
                else:
                    jc = INF
        # from a lower position j' < j: best[j'] + skip*(j-j'-1) = (best[j'] - skip*j') + skip*(j-1)
        t = best - skip * jidx
        pm = np.minimum.accumulate(t)                           # prefix min over j' <= idx
        pa = np.zeros(m + 1, int); cur = 0
        for j in range(m + 1):                                  # argmin of the prefix
            if t[j] <= t[cur]:
                cur = j
            pa[j] = cur
        lower = np.full(m + 1, INF); lower[1:] = pm[:-1] + skip * (jidx[1:] - 1)
        lower_from = np.zeros(m + 1, int); lower_from[1:] = pa[:-1]
        same = best + rep
        use_same = same < lower
        A = c + np.where(use_same, same, lower)
        A[0] = INF
        Jn = best + jc
        new = np.minimum(A, Jn)
        back.append((np.where(use_same, jidx, lower_from), A <= Jn))
        best = new
    final = best + skip * (m - jidx)
    j = int(np.argmin(final)); total = float(final[j])
    out = [0] * n
    for i in range(n - 1, -1, -1):
        prevj, assigned = back[i]
        if assigned[j]:
            out[i] = j - 1; j = int(prevj[j])
        else:
            out[i] = -1                                         # junk, position unchanged
    return total, out


def load_retakes(path):
    """{retake clip: first take} for consistent groups, and {first take: last retake}."""
    tie, last = {}, {}
    if not path or not os.path.exists(path):
        return tie, last
    for r in csv.DictReader(open(path)):
        if r['base'] and r['check'] == '':
            tie[r['clip']] = r['base']
            if r['latest'] == '1':
                last[r['base']] = r['clip']
    return tie, last


def longest_ordered(seq):
    """Indices of a longest non-decreasing subsequence of seq (list of ints)."""
    import bisect
    tails, tidx, prev = [], [], [-1] * len(seq)
    for k, v in enumerate(seq):
        j = bisect.bisect_right(tails, v)
        if j == len(tails):
            tails.append(v); tidx.append(k)
        else:
            tails[j] = v; tidx[j] = k
        prev[k] = tidx[j - 1] if j > 0 else -1
    out, k = [], tidx[-1] if tidx else -1
    while k >= 0:
        out.append(k); k = prev[k]
    return out[::-1]


def align_category(f, P, rounds, prior, retakes=({}, {}), decisions=None, log=None):
    """decisions: {clip: reviewed.load() entry} -- the reviewer's labels. A reviewed gloss is a fixed point
    (anchor) of its take and a fixed reference label for the other signers in every round; junk / multi / split
    are anchored as junk (no slot) and are never references. Anchors that are out of recording order (the signer
    signed out of the prompt order, or a review error) cannot all be honoured by a monotonic alignment: the
    longest in-order set is kept, the others are taken out of the sequence (like a retake) and keep their
    reviewed label (column anchor = 'out_of_order', listed for checking)."""
    z = np.load(f)
    D = z['D']; clips = list(z['clips']); signer = np.array(z['signer']); gid = list(z['gid'])
    gname = dict(zip(gid, z['gloss']))
    glosses = sorted(set(gid)); gpos = {g: i for i, g in enumerate(glosses)}
    name = np.array([gpos[g] for g in gid])
    cix = {c: i for i, c in enumerate(clips)}
    tie_all, last_all = retakes
    tie = {cix[r]: cix[b] for r, b in tie_all.items() if r in cix and b in cix and signer[cix[r]] == signer[cix[b]]}
    last = {cix[b]: cix[r] for b, r in last_all.items() if b in cix and r in cix and cix[r] in tie}
    takes = collections.defaultdict(list)
    for i, c in enumerate(clips):
        if i not in tie:                                        # a retake is not a slot of its own
            takes[signer[i]].append(i)
    for s in takes:
        takes[s].sort(key=lambda i: (gid[i], suffix(clips[i]), clips[i]))

    # ---- reviewed decisions -> reference labels and anchors
    import reviewed as rv
    REVIEW = np.full(len(clips), -2)                            # -2 no info, -1 junk-like, >=0 gloss index
    review_txt = [''] * len(clips); anchor_txt = [''] * len(clips)
    for c, d in (decisions or {}).items():
        if c not in cix:
            continue
        g = rv.gloss_of(d)
        i = cix[c]
        review_txt[i] = d['gid'] or d['kind']
        if g is None:
            continue
        if g == '':
            REVIEW[i] = -1
        elif g in gpos:
            REVIEW[i] = gpos[g]
        else:
            anchor_txt[i] = 'unplaced'                          # no clip of this gloss in the category: no slot
    slot_review = {}                                            # slot clip -> gloss index the slot must take
    for i in range(len(clips)):
        if i in tie or i in last or REVIEW[i] == -2:
            continue
        slot_review[i] = int(REVIEW[i])
    for b, rt in last.items():                                  # a retake group: only the last retake's decision
        if REVIEW[rt] >= 0 and REVIEW[b] >= 0 and REVIEW[rt] != REVIEW[b]:   # says what the slot is; the first take
            anchor_txt[b] = anchor_txt[rt] = 'retake_conflict'  # is the wrong sign (its gloss, if you gave one, is
            continue                                            # what was signed by mistake, not the slot's gloss)
        if REVIEW[rt] >= 0:
            slot_review[b] = int(REVIEW[rt]); anchor_txt[b] = 'slot_of_retake'
        elif REVIEW[rt] == -1:
            anchor_txt[rt] = 'retake_junk'                      # you called the retake junk: the slot stays open
    fixed_by_take, outside = {}, {}
    for s, idx in takes.items():
        pos = [k for k, i in enumerate(idx) if i in slot_review]
        glo = [(k, slot_review[idx[k]]) for k in pos if slot_review[idx[k]] >= 0]
        keep = {glo[j][0] for j in longest_ordered([g for _, g in glo])}
        fx = {}
        for k in pos:
            g = slot_review[idx[k]]
            if g >= 0 and k not in keep:
                outside[idx[k]] = g; anchor_txt[idx[k]] = 'out_of_order'
            else:
                fx[k] = g
        if outside:
            idx2 = [i for i in idx if i not in outside]
            if len(idx2) != len(idx):
                remap = {i: k for k, i in enumerate(idx2)}
                fx = {remap[idx[k]]: g for k, g in fx.items()}
                takes[s] = idx2
        fixed_by_take[s] = fx
        for k in fx:
            i = takes[s][k]
            anchor_txt[i] = anchor_txt[i] or 'anchor'

    def fixref(r):
        m = REVIEW >= -1
        for b in last:                                          # the wrong first take stays no reference
            m[b] = False
        for i in range(len(clips)):                             # nor do decisions that contradict each other
            if anchor_txt[i] == 'retake_conflict':
                m[i] = False
        r[m] = REVIEW[m]
        return r

    def refs(lab):
        r = lab.copy()
        for b in last:
            r[b] = -1                                           # the wrong first take is no reference
        return r

    lab = name.copy()
    for r in range(rounds):
        C0 = costs(gloss_scores(D, signer, fixref(refs(lab)), glosses))
        C = C0.copy()
        C[np.arange(len(C)), name] -= prior
        for b, rt in last.items():                              # the slot is scored by its last retake
            C[b] = C0[rt]; C[b, name[b]] -= prior
        new = lab.copy(); res = {}
        for s, idx in takes.items():
            fx = fixed_by_take.get(s, {})
            tot, a = dp(C[idx], P, fixed=fx)
            if fx and tot >= 1e8:                               # cannot happen after the order check; fail safe
                if log is not None:
                    log.append(f'{os.path.basename(f)} signer {s}: anchors infeasible, aligned without them')
                fixed_by_take[s] = fx = {}
                for i in idx:
                    if anchor_txt[i] == 'anchor':
                        anchor_txt[i] = 'anchor_failed'
                tot, a = dp(C[idx], P)
            for i, g in zip(idx, a):
                new[i] = g
            res[s] = (idx, tot, a)
        for i, g in outside.items():
            new[i] = g
        for rt, b in tie.items():
            new[rt] = new[b]
        changed = int((new != lab).sum()); lab = new
        if changed == 0:
            break
    # margins on the final round
    rows = []
    byclip = {}
    retaken_by = {b: clips[rt] for b, rt in last.items()}
    for s, (idx, tot, a) in res.items():
        Ct = C[idx]; fx = fixed_by_take.get(s, {})
        for k, (i, g) in enumerate(zip(idx, a)):
            if k in fx:                                         # reviewed: no alternative is allowed
                alt, keep = tot + ANCHOR_MARGIN, ANCHOR_MARGIN
            else:
                alt, _ = dp(Ct, P, forbid=(k, g, 'not'), fixed=fx)
                keep = alt - tot if g == name[i] else dp(Ct, P, forbid=(k, name[i], 'only'), fixed=fx)[0] - tot
            byclip[i] = dict(clip=clips[i], signer=s, cat=os.path.basename(f)[4:6], name_gid=gid[i], name_gloss=gname[gid[i]],
                             proposed_gid=glosses[g] if g >= 0 else 'junk', proposed_gloss=gname[glosses[g]] if g >= 0 else '',
                             changed=int(g != name[i]), margin=round(alt - tot, 3),
                             cost_keep_name=round(keep, 3) if g != name[i] else 0.0,
                             cost_name=round(float(C0[i, name[i]]), 3),
                             cost_proposed=round(float(C[i, g] + (prior if g == name[i] else 0)), 3) if g >= 0 else '',
                             in_v1=int(z['in_v1'][i]), match_rank=int((C0[i] < C0[i, g]).sum()) + 1 if g >= 0 else '',
                             retake_of='', retaken_by=retaken_by.get(i, ''), retake_rank='',
                             reviewed=review_txt[i], anchor=anchor_txt[i])
    for i, g in outside.items():                                # out-of-order reviewed clips: their own label
        byclip[i] = dict(clip=clips[i], signer=signer[i], cat=os.path.basename(f)[4:6], name_gid=gid[i],
                         name_gloss=gname[gid[i]], proposed_gid=glosses[g], proposed_gloss=gname[glosses[g]],
                         changed=int(g != name[i]), margin=ANCHOR_MARGIN, cost_keep_name=ANCHOR_MARGIN if g != name[i] else 0.0,
                         cost_name=round(float(C0[i, name[i]]), 3), cost_proposed=round(float(C0[i, g]), 3),
                         in_v1=int(z['in_v1'][i]), match_rank=int((C0[i] < C0[i, g]).sum()) + 1, retake_of='',
                         retaken_by=retaken_by.get(i, ''), retake_rank='', reviewed=review_txt[i], anchor=anchor_txt[i])
    for rt, b in tie.items():
        g = lab[b]; br = byclip[b]
        rank = int((C0[rt] < C0[rt, g]).sum()) + 1 if g >= 0 else ''
        byclip[rt] = dict(br, clip=clips[rt], name_gid=gid[rt], name_gloss=gname[gid[rt]], changed=int(g != name[rt]),
                          cost_keep_name=br['cost_keep_name'] if g != name[rt] else 0.0,
                          cost_name=round(float(C0[rt, name[rt]]), 3),
                          cost_proposed=round(float(C0[rt, g]), 3) if g >= 0 else '',
                          in_v1=int(z['in_v1'][rt]), match_rank=rank, retake_of=clips[b], retaken_by='', retake_rank=rank,
                          reviewed=review_txt[rt], anchor=anchor_txt[rt])
        if retaken_by.get(b) == clips[rt]:
            br['retake_rank'] = rank
    rows = list(byclip.values())
    if decisions:                                               # what the aligner proposes without your decisions:
        base = {r['clip']: r['proposed_gid'] for r in align_category(f, P, rounds, prior, retakes)}
        for r in rows:                                          # finalize_v2.py sends a clip your decisions moved,
            r['proposed_no_review'] = base.get(r['clip'], '')   # with a low margin, to review (never 'keep')
    else:
        for r in rows:
            r['proposed_no_review'] = r['proposed_gid']
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('pairwise'); ap.add_argument('out'); ap.add_argument('--cats', default='')
    ap.add_argument('--rounds', type=int, default=3)
    ap.add_argument('--skip', type=float, default=0.15); ap.add_argument('--repeat', type=float, default=0.25)
    ap.add_argument('--junk', type=float, default=0.35); ap.add_argument('--prior', type=float, default=0.08)
    ap.add_argument('--retakes', default=os.path.expanduser('~/tsl-one-s-v2/work/v2_retakes.csv'))
    ap.add_argument('--no-retakes', action='store_true', help='treat retakes as ordinary clips (the old behaviour)')
    ap.add_argument('--decisions', default=os.path.expanduser('~/tsl-one-s-v2/review/decisions.csv'))
    ap.add_argument('--no-decisions', action='store_true', help='ignore the reviewer\'s decisions (the old behaviour)')
    a = ap.parse_args()
    DEC = {}
    if not a.no_decisions:
        import reviewed as rv
        DEC, bad = rv.load(a.decisions)
        print(f'reviewed decisions: {len(DEC)} used ({a.decisions})')
        for c, why in bad:
            print(f'  NOT USED {c}: {why}')
    LOG = []
    RT = ({}, {}) if a.no_retakes else load_retakes(a.retakes)
    if not a.no_retakes:
        print(f'retakes: {len(RT[0])} tied to {len(RT[1])} first takes ({a.retakes})')
    P = dict(skip=a.skip, repeat=a.repeat, junk=a.junk)
    files = sorted(glob.glob(os.path.join(a.pairwise, 'cat_*.npz')))
    if a.cats:
        files = [f for f in files if os.path.basename(f)[4:6] in a.cats.split(',')]
    rows = []
    for k, f in enumerate(files, 1):
        rows += align_category(f, P, a.rounds, a.prior, RT, DEC, LOG)
        if os.environ.get('PIPELINE_PROGRESS'):                 # for after_review.py's progress bar
            print(f'progress {k}/{len(files)}', flush=True)
    rows.sort(key=lambda r: r['clip'])
    with open(a.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    ch = sum(r['changed'] for r in rows)
    an = collections.Counter(r['anchor'] for r in rows if r['anchor'])
    print('anchors:', dict(an))
    for l in LOG:
        print('  WARNING', l)
    print(f'{len(rows)} clips, {ch} proposed changes ({ch / len(rows):.1%}), junk {sum(r["proposed_gid"] == "junk" for r in rows)}')
