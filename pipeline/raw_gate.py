"""Known-answer gate: may anything in this school be accepted automatically?

usage: raw_gate.py SCHOOL
Known answers: existing clips placed clearly in the originals whose labels are confirmed (Desktop clips kept by the
aligner and matcher or linked to V1) and V1 release clips (labels after the label updates). For each, the slot
whose window holds the clip's middle frame is found; the spoken word (heard clearly) is compared with the known
label, and the slot's cut with the clip's frames.
Only ELIGIBLE comparisons are scored (the author's decision, 2026-12-07): slots that could be accepted automatically
at all. Eligibility is decided WITHOUT looking at the known label, the other camera or the matcher, so it cannot
remove disagreements on purpose:
  word heard clearly (kind word, not ambiguous); not a retake / first take; no file-level pose problem (POSE_BAD
  in the slot's flags); no file problem that blocks automatic use (FILE_BLOCK in the ledger's issues).
The cut overlap is scored on the eligible slots whose cut has no flag (only an unflagged cut can be a new cut; a
flagged one always goes to review). The numbers over all heard slots are kept in the output as all_* for comparison.
Pass (all must hold):
  n   >= MIN_N eligible comparisons (and >= MIN_N unflagged cuts for the overlap)
  agreement of the spoken word with the known label >= AGREE
  cut overlap IoU >= 0.5 for >= IOU_SHARE of the unflagged cuts
Output work/raw/gate/<school>.json (passed, why, numbers) and work/raw/gate/<school>_detail.csv (every comparison,
so each disagreement can be looked at: it is either a recogniser error or an error in the existing label).
"""
import collections, csv, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import raw_common as rc
from raw_verdict import iou, POSE_BAD, FILE_BLOCK

MIN_N, AGREE, IOU_SHARE = 30, 0.95, 0.90


def run(school):
    P = [p for p in csv.DictReader(open(f'{rc.W}/place/{school}.csv', encoding='utf-8'))
         if p['clear'] == '1' and (p['label_status'] == 'confirmed' or p['source'] == 'release') and not p['same_place']]
    L = rc.load_ledger()
    S = collections.defaultdict(list)
    for s in csv.DictReader(open(f'{rc.W}/slots/{school}.csv', encoding='utf-8')):
        S[s['rid']].append(s)
    det = []
    for p in P:
        mid = (int(p['start_f']) + int(p['end_f'])) // 2
        hit = [s for s in S.get(p['rid'], []) if s['win_start_f'] != '' and int(s['win_start_f']) <= mid < int(s['win_end_f'])]
        s = hit[0] if hit else None
        heard = bool(s) and s['kind'] == 'word' and s['ambiguous'] == '0'
        o = iou(int(s['start_f']), int(s['end_f']) + 1, int(p['start_f']), int(p['end_f'])) if s and s['start_f'] != '' else 0
        why_not = []
        if not heard:
            why_not.append('word not heard clearly')
        if s and s['retake']:
            why_not.append(s['retake'])
        if s and any(f in s['flags'] for f in POSE_BAD):
            why_not.append('pose of the file unreliable')
        if any(k in FILE_BLOCK for k in L[p['rid']]['issues'].split(';') if k):
            why_not.append('file problem')
        det.append(dict(clip=p['clip'], source=p['source'], label=p['label'], rid=p['rid'], slot=s['slot'] if s else '',
                        spoken=s['gid'] if s else '', kind=s['kind'] if s else '', heard=int(heard),
                        agree=int(heard and s['gid'] == p['label']) if heard else '', iou=round(o, 2),
                        eligible=int(not why_not), why_not='; '.join(why_not), cut_flags=s['flags'] if s else ''))
    allc = [d for d in det if d['heard']]
    cmp_ = [d for d in det if d['eligible']]
    cut = [d for d in cmp_ if not d['cut_flags']]
    n = len(cmp_)
    ag = sum(d['agree'] for d in cmp_) / n if n else 0
    io = sum(d['iou'] >= 0.5 for d in cut) / len(cut) if cut else 0
    why = []
    if n < MIN_N:
        why.append(f'only {n} eligible known answers (need {MIN_N})')
    if len(cut) < MIN_N:
        why.append(f'only {len(cut)} unflagged cuts with a known answer (need {MIN_N})')
    if ag < AGREE:
        why.append(f'spoken word agrees with the known label on {ag:.1%} (need {AGREE:.0%})')
    if io < IOU_SHARE:
        why.append(f'cut overlaps the known clip (IoU >= 0.5) on {io:.1%} (need {IOU_SHARE:.0%})')
    res = dict(school=school, passed=not why, why='; '.join(why) or 'ok', scored='eligible', n_known=len(det),
               n_heard=len(allc), n_eligible=n, n_cut=len(cut), agreement=round(ag, 4), iou_ok=round(io, 4),
               all_agreement=round(sum(d['agree'] for d in allc) / len(allc), 4) if allc else 0,
               all_iou_ok=round(sum(d['iou'] >= 0.5 for d in allc) / len(allc), 4) if allc else 0,
               heard_share=round(len(allc) / len(det), 3) if det else 0)
    os.makedirs(f'{rc.W}/gate', exist_ok=True)
    json.dump(res, open(f'{rc.W}/gate/{school}.json', 'w'), indent=1)
    rc.write_csv(f'{rc.W}/gate/{school}_detail.csv', det,
                 ['clip', 'source', 'label', 'rid', 'slot', 'spoken', 'kind', 'heard', 'agree', 'iou', 'eligible',
                  'why_not', 'cut_flags'])
    rc.log(json.dumps(res))
    return res


if __name__ == '__main__':
    run(sys.argv[1])
