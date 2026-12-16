"""Step 6: decide each slot: keep an existing clip, accept a new cut, or send it to the author (with reasons).

usage: raw_verdict.py SCHOOL [--audit 0.03]
Sources (RAW_PIPELINE_SAFETY.md): A spoken word (slots), B the same moment heard by another camera (sync),
C cross-signer pose matcher (confirmed clips of OTHER signers only; the promoted learned matcher if there is one,
see matcher_infer.py, else DTW), D existing clip placed at the same place.
The signer must be confirmed (raw_signer.py), the school must have passed its known-answer gate (raw_gate.py).

Auto rules (everything else -> review):
  keep      D placed clearly with IoU >= 0.5, D's label confirmed, A heard clearly (word, not ambiguous) and equal to
            D, B not disagreeing, file signer confirmed and equal to D's signer, D not long, D not sharing its place
            with another clip, not a retake / first take
  new       no D; A heard clearly and not ambiguous; B AGREES (another camera's microphone heard the same gloss at
            the same moment: C alone is not a second source, it ranks the true gloss first only ~2/3 of the time and
            similar signs share its top 3); C ranks A's gloss in the top 3; the cut has no flag; signer confirmed;
            not a retake / first take
  Pose problems of the file (frame count mismatch, no pose) block keep as well: D was placed with that pose.
  After that: a gloss accepted twice for one signer -> all its slots to review; a random AUDIT share of the
  automatic items (fixed by a hash of the slot, so it is stable between runs) -> review, blind.

Output work/raw/verdict/<school>.csv, one row per slot:
  slot, rid, cat, signer, gid (A), gloss_en, kind, sim, ambiguous, start_f, end_f, fps, flags, retake, replaced_by,
  b (agree/disagree/none + gid), c_rank, c_top (top 5 gids), c_ref (nearest reference clip of A's gloss),
  d_clip, d_label, d_status, d_iou, verdict (keep/new/review), priority (1 label conflict, 2 label needed,
  3 cut check only), reasons, audit
and work/raw/verdict/<school>_missing.csv: glosses of a signer's category list with no slot and no existing clip.
"""
import argparse, collections, csv, hashlib, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import raw_common as rc
import split_long as sl
import matcher_infer as mi

AUTO_RANK = 3
POSE_BAD = ('frame count mismatch', 'no pose')     # file-level pose problems: nothing automatic
FILE_BLOCK = {'vfr': 'variable frame rate (frame numbers unsafe)',
              'frames_vs_duration': 'frame count does not fit the duration (frame numbers unsafe)',
              'rotated': 'rotated video (orientation of pose and preview to be checked)',
              'no_audio': 'no sound: the label cannot be confirmed by the spoken word',
              'no_category': 'file outside a category folder: category proposed from the words',
              'interlaced': 'interlaced video: pose quality not yet checked against the G: copy'}


def iou(a0, a1, b0, b1):
    o = min(a1, b1) - max(a0, b0)
    return max(0, o) / (max(a1, b1) - min(a0, b0)) if o > 0 else 0.0


def audited(slot, share):
    return int(hashlib.sha256(slot.encode()).hexdigest()[:8], 16) / 0xffffffff < share


def load_pose(rid):
    z = np.load(rc.pose_path(rid))
    return dict(pose=z['pose'], lh=z['lh'], rh=z['rh'], w=int(z['width']), h=int(z['height']), fps=float(z['fps']))


def b_reading(s, pairs, words):
    """the gloss heard by another camera at the same moment."""
    if not s['gid'] or s['word_start'] == '':
        return 'none', ''
    t = (float(s['word_start']) + float(s['word_end'])) / 2
    seen = []
    for other, off in pairs.get(s['rid'], []):
        for w in words.get(other, []):
            if float(w['start']) - 0.3 <= t + off <= float(w['end']) + 0.3 and w['kind'] in ('word', 'uncertain') and w['gid']:
                seen.append(w['gid'])
    if not seen:
        return 'none', ''
    if s['gid'] in seen:
        return 'agree', s['gid']
    return 'disagree', collections.Counter(seen).most_common(1)[0][0]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('school'); ap.add_argument('--audit', type=float, default=0.03)
    a = ap.parse_args(); school = a.school
    L = rc.load_ledger()
    S = list(csv.DictReader(open(f'{rc.W}/slots/{school}.csv', encoding='utf-8')))
    signer = {r['rid']: r for r in csv.DictReader(open(f'{rc.W}/signer/{school}.csv', encoding='utf-8'))}
    P = list(csv.DictReader(open(f'{rc.W}/place/{school}.csv', encoding='utf-8'))) if os.path.exists(f'{rc.W}/place/{school}.csv') else []
    words = collections.defaultdict(list)
    for w in csv.DictReader(open(f'{rc.W}/words/{school}.csv', encoding='utf-8')):
        words[w['rid']].append(w)
    pairs = collections.defaultdict(list)
    sp = f'{rc.W}/sync/{school}.csv'
    for r in (csv.DictReader(open(sp)) if os.path.exists(sp) else []):
        pairs[r['rid_a']].append((r['rid_b'], float(r['offset_s']))); pairs[r['rid_b']].append((r['rid_a'], -float(r['offset_s'])))
    gate_f = f'{rc.W}/gate/{school}.json'
    gate = json.load(open(gate_f)) if os.path.exists(gate_f) else {'passed': False, 'why': 'gate not run'}
    placed = collections.defaultdict(list)
    for p in P:
        if p['rid']:
            placed[p['rid']].append(p)
    T = dict(zip(('clips', 'lab', 'ext', 'med', 'gname', 'glist'), sl.read_tables()))
    refs = {}
    poses = {}
    out = []
    for s in sorted(S, key=lambda s: (s['cat'], s['rid'], int(s['seg'] or 0))):
        rid, cat = s['rid'], s['cat']
        rc.check_source(rid, L)
        sg = signer.get(rid, {})
        who = sg.get('signer') if sg.get('status') == 'confirmed' else ''
        reasons = []
        if not gate.get('passed'):
            reasons.append(f"school gate not passed ({gate.get('why', '')})")
        if sg.get('status') != 'confirmed':
            reasons.append(f"signer of the file not confirmed ({sg.get('status', 'unknown')}"
                           f"{': proposed ' + sg['proposed'] if sg.get('proposed') else ''})")
        if who == 'none':
            reasons.append('author: file not usable')
        for k in L[rid]['issues'].split(';'):              # file problems found by the inventory (raw_probe.py)
            if k in FILE_BLOCK:
                reasons.append(f'file: {FILE_BLOCK[k]}')
        has_cut = s['start_f'] != ''
        s0, s1 = (int(s['start_f']), int(s['end_f'])) if has_cut else (0, 0)
        # D: existing clip at the same place
        d = None; part = []
        for p in placed.get(rid, []):
            o = iou(s0, s1 + 1, int(p['start_f']), int(p['end_f'])) if has_cut else 0
            if o >= 0.5 and (d is None or o > d[1]):
                d = (p, o)
            elif o > 0.1:
                part.append(p['clip'])
        # B
        b, bg = b_reading(s, pairs, words)
        # C: cross-signer matcher (references of other signers only; needs the signer)
        c_rank, c_top, c_ref, c_refs = '', '', '', {}
        if has_cut and who and who != 'none':
            if cat not in refs:
                refs[cat] = sl.build_refs(cat, T['clips'], T['lab'], T['med'])
            X, Xm, meta = refs[cat]
            if len(meta):
                sl.G.update(X=X, Xm=Xm, meta=meta, matcher=mi.active())   # learned matcher if promoted, else DTW
                if rid not in poses:
                    poses.clear(); poses[rid] = load_pose(rid)
                F = sl.feats(poses[rid], s0, s1 + 1)
                sc = sl.gloss_scores(F, who) if F is not None else {}
                if sc:
                    order = sorted(sc, key=lambda g: sc[g][0])
                    c_top = '/'.join(order[:5])
                    c_rank = sl.rank_of(sc, s['gid']) if s['gid'] else ''
                    c_ref = sc[s['gid']][1] if s['gid'] in sc else ''
                    c_refs = {g: [round(sc[g][0], 4), sc[g][1]] for g in order[:8]}
                    for g in (s['gid'], d[0]['label'] if d else '', bg):
                        if g and g in sc:
                            c_refs[g] = [round(sc[g][0], 4), sc[g][1]]
        clear_word = s['kind'] == 'word' and s['ambiguous'] == '0' and bool(s['gid'])
        row = dict(slot=s['slot'], rid=rid, cat=cat, signer=who or sg.get('proposed', ''), gid=s['gid'], gloss_en=s['gloss_en'],
                   kind=s['kind'], sim=s['sim'], ambiguous=s['ambiguous'], text=s['text'], word_start=s['word_start'],
                   word_end=s['word_end'], start_f=s['start_f'], end_f=s['end_f'], fps=s['fps'], win_start_f=s['win_start_f'],
                   win_end_f=s['win_end_f'], alt_runs=s['alt_runs'], flags=s['flags'], retake=s['retake'],
                   replaced_by=s['replaced_by'], b=b, b_gid=bg, c_rank=c_rank, c_top=c_top, c_ref=c_ref,
                   c_refs=json.dumps(c_refs),
                   d_clip=d[0]['clip'] if d else '', d_label=d[0]['label'] if d else '', d_status=d[0]['label_status'] if d else '',
                   d_iou=round(d[1], 2) if d else '', d_start_f=d[0]['start_f'] if d else '', d_end_f=int(d[0]['end_f']) - 1 if d else '', d_signer=d[0]['signer'] if d else '', partly=' '.join(part),
                   verdict='review', priority=2, reasons='', audit=0)
        # label-level reasons
        if not s['gid']:
            reasons.append('no word heard for this announcement: label by eye')
        elif s['kind'] == 'inferred':
            reasons.append('word not heard; gloss guessed from its neighbours (a positional guess): check')
        elif s['kind'] == 'uncertain':
            reasons.append(f"word heard unclearly ('{s['text']}' ~ {s['gloss_en']}, similarity {s['sim']})")
        if s['ambiguous'] == '1':
            reasons.append(f"the word sounds like two glosses ({s['gid']} / {s['gid2']})")
        if b == 'disagree':
            reasons.append(f'another camera heard {bg} at the same moment'); row['priority'] = 1
        if s['retake']:
            reasons.append(f"{s['retake']}{' (replaced by ' + s['replaced_by'] + ')' if s['replaced_by'] else ''}: never automatic")
        if d:
            p = d[0]
            if p['clear'] != '1':
                reasons.append(f"existing clip {p['clip']} placed here but not clearly")
            if p['label_status'] != 'confirmed':
                reasons.append(f"existing clip {p['clip']} label not confirmed ({p['label_status']})")
            if s['gid'] and p['label'] != s['gid']:
                reasons.append(f"spoken word {s['gid']} {s['gloss_en']} but existing clip {p['clip']} is labelled {p['label']}")
                row['priority'] = 1
            if who and p['signer'] != who:
                reasons.append(f"existing clip {p['clip']} is signer {p['signer']} but the file is signer {who}"); row['priority'] = 1
            if p['same_place']:
                reasons.append(f"existing clip {p['clip']} shares its footage with {p['same_place']}"); row['priority'] = 1
            if T['clips'].get(p['clip']) and sl.is_long(T['clips'][p['clip']], T['med']):
                reasons.append(f"existing clip {p['clip']} is long (several signs?)")
            bad = [f for f in POSE_BAD if f in s['flags']]
            if bad:
                reasons.append(f"pose of the file unreliable ({', '.join(bad)}): the existing clip's place is unsure")
            if not reasons:
                row['verdict'] = 'keep'
        else:
            if part:
                reasons.append(f"existing clip(s) {' '.join(part)} cover part of this sign: merged or cut differently")
            if s['flags']:
                reasons.append('cut: ' + s['flags']); row['priority'] = min(row['priority'], 3) if clear_word else row['priority']
            if s['gid'] and who and c_rank == '':
                reasons.append('matcher could not compare (no pose or no references)')
            elif s['gid'] and c_rank != '' and int(c_rank) > AUTO_RANK:
                reasons.append(f"the pose matcher ranks {s['gid']} #{c_rank} (top: {c_top.split('/')[0]})")
            if s['gid'] and b == 'none':
                reasons.append('no other camera heard this announcement: a new cut needs two microphones')
            if not reasons:
                row['verdict'] = 'new'
        if row['verdict'] == 'review' and row['priority'] != 1 and clear_word and all(
                r.startswith('cut:') for r in reasons):
            row['priority'] = 3
        row['reasons'] = ' | '.join(reasons)
        out.append(row)
    # a shift in the existing clips: several label conflicts in one file
    conf = collections.Counter(r['rid'] for r in out if 'but existing clip' in r['reasons'])
    for r in out:
        if conf[r['rid']] >= 3 and 'but existing clip' in r['reasons']:
            r['reasons'] += f" | {conf[r['rid']]} conflicts in this file: possible numbering shift in the existing clips"
    # uniqueness: a gloss accepted twice for one signer
    acc = collections.defaultdict(list)
    for r in out:
        if r['verdict'] in ('keep', 'new'):
            acc[(r['signer'], r['cat'], r['gid'])].append(r)
    for k, rs in acc.items():
        if len(rs) > 1:
            for r in rs:
                r['verdict'] = 'review'; r['priority'] = 1
                r['reasons'] = f"gloss {k[2]} would be accepted {len(rs)} times for signer {k[0]}: " + ' '.join(x['slot'] for x in rs if x is not r)
    # audit sample
    for r in out:
        if r['verdict'] in ('keep', 'new') and audited(r['slot'], a.audit):
            r['audit'] = 1; r['verdict'] = 'review'; r['priority'] = 2; r['reasons'] = 'audit sample (blind)'
    rc.write_csv(f'{rc.W}/verdict/{school}.csv', out)
    # completeness per signer x category
    gl = collections.defaultdict(list)
    for g in csv.DictReader(open(f'{rc.H}/work/gloss_thai.csv', encoding='utf-8')):
        gl[g['category']].append(g)
    have = collections.defaultdict(set)
    for r in out:
        if r['gid'] and r['signer']:
            have[(r['signer'], r['cat'])].add(r['gid'])
    for p in P:
        if p['label']:
            have[(p['signer'], p['cat'])].add(p['label'])
    miss = []
    for (sgn, cat), g in sorted(have.items()):
        for x in gl.get(cat, []):
            if x['gid'] not in g:
                miss.append(dict(signer=sgn, cat=cat, gid=x['gid'], gloss_en=x['english'], gloss_th=x['thai']))
    rc.write_csv(f'{rc.W}/verdict/{school}_missing.csv', miss, ['signer', 'cat', 'gid', 'gloss_en', 'gloss_th'])
    c = collections.Counter(r['verdict'] for r in out)
    rc.log(f"{school}: {len(out)} slots: {dict(c)}; review priority {dict(collections.Counter(r['priority'] for r in out if r['verdict'] == 'review'))}; "
           f"audit {sum(r['audit'] for r in out)}; missing glosses {len(miss)}; gate {'passed' if gate.get('passed') else 'NOT passed'}; "
           f"matcher C: {mi.active().name if mi.active() else 'dtw'}")
