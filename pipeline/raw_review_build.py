"""Build the review items for the Originals page (review/originals.html) from the verdicts.

usage: raw_review_build.py SCHOOL [SCHOOL ...] [--catch 0.02]
Output work/raw/review_items.json:
  built (time; every save must carry it, so a page opened before a rebuild is refused), glossbook {cat: [[gid, en, th]]},
  items: one per slot to review (verdict 'review', all priorities) plus hidden known-answer items
  signer_groups: groups of originals whose signer is not confirmed yet
Every item holds what the page needs: the file, the window to play (from just before the announcement to the
next announcement), the proposed cut, hand activity, the words heard in the window, the candidates (spoken word,
existing clip label, other camera, matcher top) each with a reference clip of another signer, and the reasons.
Hidden known-answer items ("catch"): a share of the slots the pipeline would keep automatically (spoken word, matcher
and existing confirmed label all agree) is put into the queue looking exactly like the others. The page does not
know which they are; the server compares the reviewer's choice with the known label afterwards
(raw_validate.py). They measure the reviewer's accuracy and attention.
When the school's gate has failed (or a signer is unconfirmed), nothing is kept automatically, so catch items are
also drawn from review slots whose sources all agree (existing confirmed clip placed clearly, spoken word heard
clearly and equal to its label, no other camera disagreeing, not a retake) and whose only reasons are school-wide
(SCHOOL_WIDE). Those keep their own reasons, so they look exactly like the slots around them. The known answer is
the existing clip's label and its own frames.
"""
import argparse, collections, csv, hashlib, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import raw_common as rc
from raw_slots import activity

SCHOOL_WIDE = ('school gate not passed', 'signer of the file not confirmed')


def sure(v):
    """a review slot whose answer is known as surely as a 'keep': only school-wide reasons hold it back."""
    rs = [r for r in v['reasons'].split(' | ') if r]
    return (v['verdict'] == 'review' and v['d_clip'] and v['d_status'] == 'confirmed' and v['kind'] == 'word'
            and v['ambiguous'] == '0' and v['gid'] and v['gid'] == v['d_label'] and v['b'] != 'disagree'
            and not v['retake'] and rs and all(r.startswith(SCHOOL_WIDE) for r in rs))

OUT = f'{rc.W}/review_items.json'
PRE, POST = 1.0, 0.5             # seconds of the window shown before the announcement and after the next one starts


def glossbook():
    gb = collections.defaultdict(list)
    for g in csv.DictReader(open(f'{rc.H}/work/gloss_thai.csv', encoding='utf-8')):
        gb[g['category']].append([g['gid'], g['english'], g['thai']])
    return gb


def pick(slot, share, salt):
    return int(hashlib.sha256((salt + slot).encode()).hexdigest()[:8], 16) / 0xffffffff < share


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('schools', nargs='+'); ap.add_argument('--catch', type=float, default=0.02)
    a = ap.parse_args()
    L = rc.load_ledger()
    gb = glossbook()
    gname = {(c, g[0]): g[1] for c, v in gb.items() for g in v}
    items, groups, catch_ids = [], [], []
    for school in a.schools:
        V = list(csv.DictReader(open(f'{rc.W}/verdict/{school}.csv', encoding='utf-8')))
        words = collections.defaultdict(list)
        for w in csv.DictReader(open(f'{rc.W}/words/{school}.csv', encoding='utf-8')):
            words[w['rid']].append(w)
        act = {}
        for v in V:
            catch = (v['verdict'] == 'keep' or sure(v)) and pick(v['slot'], a.catch, 'catch')
            shown_as_is = catch and v['verdict'] == 'review'      # keeps its own (school-wide) reasons
            if v['verdict'] != 'review' and not catch:
                continue
            rid = v['rid']; led = L[rid]
            fps = float(v['fps'] or led['fps'] or 30)
            if rid not in act:
                act.clear()
                p = rc.pose_path(rid)
                act[rid] = activity(p) if os.path.exists(p) else None
            A = act[rid]
            n = A[5] if A else int(led['nb_frames'] or 0)
            ws = float(v['word_start'] or 0)
            a0 = max(0, int((ws - PRE) * fps))
            we = int(v['win_end_f']) if v['win_end_f'] else int((ws + 6) * fps)
            b0 = min(n, we + int(POST * fps))
            if b0 - a0 > 60 * fps:                     # very long windows (end of file): cap at 60 s
                b0 = a0 + int(60 * fps)
            hgt = []
            if A:
                z = np.load(rc.pose_path(rid))
                P = z['pose'][a0:b0, :, :2].astype(np.float32)
                asp = float(z['width']) / float(z['height'])
                s = np.linalg.norm((P[:, 11] - P[:, 12]) * [asp, 1], axis=1) + 1e-6
                sh = (P[:, 11, 1] + P[:, 12, 1]) / 2
                y = (np.fmin(P[:, 15, 1], P[:, 16, 1]) - sh) / s
                Pall = z['pose'][:, :, :2].astype(np.float32)
                sa = np.linalg.norm((Pall[:, 11] - Pall[:, 12]) * [asp, 1], axis=1) + 1e-6
                ya = (np.fmin(Pall[:, 15, 1], Pall[:, 16, 1]) - (Pall[:, 11, 1] + Pall[:, 12, 1]) / 2) / sa
                rest = np.nanpercentile(ya, 90) if np.isfinite(ya).any() else 0
                hgt = [round(float(x), 2) for x in np.nan_to_num(rest - y, nan=0.0)]
            heard = [dict(t0=float(w['start']), t1=float(w['end']), text=w['text'], gid=w['gid'], kind=w['kind'])
                     for w in words[rid] if float(w['end']) >= a0 / fps and float(w['start']) <= b0 / fps]
            refs = json.loads(v['c_refs'] or '{}')
            cands = []

            def add(g, tag):
                if not g:
                    return
                for c in cands:
                    if c['gid'] == g:
                        c['tags'].append(tag); return
                cands.append(dict(gid=g, gloss=gname.get((v['cat'], g), '?'), tags=[tag],
                                  ref=(refs.get(g) or [None, None])[1]))
            if v['gid']:
                add(v['gid'], f"spoken ({v['kind']})")
            if v['d_label']:
                add(v['d_label'], f"existing clip {v['d_clip']}")
            if v['b_gid']:
                add(v['b_gid'], 'other camera')
            for k, g in enumerate((v['c_top'] or '').split('/')):
                add(g, f'matcher #{k + 1}')
            it = dict(id=v['slot'], school=school, rid=rid, cat=v['cat'], signer=v['signer'], fps=fps, a0=a0, b0=b0,
                      word_start=ws, word_end=float(v['word_end'] or ws), text=v['text'],
                      start_f=int(v['start_f']) if v['start_f'] else None, end_f=int(v['end_f']) if v['end_f'] else None,
                      win=[int(v['win_start_f'] or a0), int(v['win_end_f'] or b0)],
                      alt=json.loads(v['alt_runs'] or '[]'), hgt=hgt, heard=heard, cands=cands,
                      d=dict(clip=v['d_clip'], label=v['d_label'], status=v['d_status'], iou=v['d_iou']) if v['d_clip'] else None,
                      b=dict(state=v['b'], gid=v['b_gid']), retake=v['retake'], replaced_by=v['replaced_by'],
                      # catch and audit items look the same (and like any item without other reasons)
                      priority=int(v['priority']) if shown_as_is else 2 if (catch or v['audit'] == '1') else int(v['priority']),
                      reasons=[r for r in v['reasons'].split(' | ') if r] if shown_as_is else ['check label and cut']
                      if (catch or v['audit'] == '1') else [r for r in v['reasons'].split(' | ') if r],
                      sig=f"{led['size']}:{led['mtime']}")
            items.append(it)
            if catch:
                known = (v['d_start_f'], v['d_end_f']) if v['d_clip'] else (v['start_f'], v['end_f'])   # the existing clip's own frames
                catch_ids.append(dict(id=v['slot'], label=v['d_label'] or v['gid'], start_f=known[0], end_f=known[1]))
        sg = f'{rc.W}/signer/{school}.csv'
        if os.path.exists(sg):
            G = collections.defaultdict(list)
            for r in csv.DictReader(open(sg, encoding='utf-8')):
                G[r['group']].append(r)
            for g, rs in sorted(G.items()):
                if all(r['status'] == 'confirmed' for r in rs):
                    continue
                props = collections.Counter(r['proposed'] for r in rs if r['proposed'])
                groups.append(dict(group=g, school=school, n=len(rs), files=[r['rid'] for r in rs][:200],
                                   proposed=props.most_common(1)[0][0] if props else '',
                                   proposals=dict(props), statuses=dict(collections.Counter(r['status'] for r in rs)),
                                   notes=sorted({r['note'] for r in rs if r['note']})[:5],
                                   conflicts=[r['rid'] for r in rs if r['status'] == 'conflict'][:20]))
    # catch items are recorded only here (the page never gets this list)
    catch = sorted(catch_ids, key=lambda c: c['id'])
    built = time.strftime('%Y-%m-%d %H:%M:%S')
    json.dump(dict(built=built, glossbook=gb, items=items, signer_groups=groups), open(OUT + '.tmp', 'w'), ensure_ascii=False)
    os.replace(OUT + '.tmp', OUT)
    json.dump(dict(built=built, catch=catch), open(f'{rc.W}/review_catch.json', 'w'))
    rc.log(f'{len(items)} review items ({len(catch)} hidden known-answer items), {len(groups)} signer groups to confirm')
