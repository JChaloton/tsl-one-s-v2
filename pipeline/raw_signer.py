"""Step 4: which signer is in each original file. Two independent sources must agree, and the author confirms.

usage: raw_signer.py SCHOOL
Sources
  placed   existing clips placed clearly in this file (raw_place.py) -> their signer
  camera   files of the same camera series and recording date form a group; a file with no placed clips gets the
           signer of its group only when its nearest placed neighbours before and after it (by camera number) agree
Author decisions: work/raw/signer_decisions.csv (group = a group key or one rid, signer, reviewer, time; the latest
row per key counts, and a decision for one file wins over its group's;
signer 'none' = no signer of the dataset / not usable). Written by the review page (Signers view).

Output work/raw/signer/<school>.csv, one row per original:
  rid, group, votes (signer:n placed clips), proposed, how (placed / camera / none), author, signer, status, note
status:
  confirmed      the author confirmed the group, and no placed clip in the file contradicts it
  proposed       a proposal exists but the author has not confirmed the group yet  -> nothing automatic
  conflict       placed clips of two signers in one file, or the author's signer contradicts placed clips
  unknown        no proposal and no author decision
Only 'confirmed' files can produce automatic labels.
"""
import collections, csv, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import raw_common as rc
from retake_lib import camera

DEC = f'{rc.W}/signer_decisions.csv'
MIN_VOTES = 2


def group_of(led):
    cam = camera(led['file'])
    series = cam[0] if cam else 'nocam'
    m = re.match(r'^(20\d{6})_', led['file'])
    date = m.group(1) if m else (led['creation_time'] or '')[:10].replace('-', '')
    return f"{led['school']}|{series}|{date or 'nodate'}", (cam[1] if cam else 0)


def decisions():
    out = {}
    if os.path.exists(DEC):
        for r in csv.DictReader(open(DEC, encoding='utf-8')):
            out[r['group']] = r
    return out


def run(school):
    L = rc.load_ledger()
    led = [r for r in L.values() if r['school'] == school and r['use'] == '1']
    pl = f'{rc.W}/place/{school}.csv'
    votes = collections.defaultdict(collections.Counter)
    if os.path.exists(pl):
        for r in csv.DictReader(open(pl, encoding='utf-8')):
            if r['clear'] == '1':
                votes[r['rid']][r['signer']] += 1
    dec = decisions()
    grp = collections.defaultdict(list)
    for r in led:
        g, num = group_of(r)
        grp[g].append((num, r['rid']))
    out = []
    for g, fl in grp.items():
        fl.sort()
        voted = [(i, votes[rid].most_common(1)[0][0]) for i, (num, rid) in enumerate(fl)
                 if votes[rid] and votes[rid].most_common(1)[0][1] >= MIN_VOTES]
        for i, (num, rid) in enumerate(fl):
            a = (dec.get(rid) or dec.get(g) or {}).get('signer', '')      # a decision for one file wins over its group's
            v = votes[rid]
            row = dict(rid=rid, group=g, votes=' '.join(f'{s}:{n}' for s, n in v.most_common()), proposed='', how='none',
                       author=a, signer='', status='unknown', note='')
            strong = [s for s, n in v.items() if n >= MIN_VOTES]
            if len(strong) > 1:
                row.update(status='conflict', note='placed clips of several signers in one file')
            elif v and v.most_common(1)[0][1] >= MIN_VOTES:
                row.update(proposed=v.most_common(1)[0][0], how='placed')
            else:
                prev = [s for j, s in voted if j < i]; nxt = [s for j, s in voted if j > i]
                if prev and nxt and prev[-1] == nxt[0]:
                    row.update(proposed=prev[-1], how='camera')
                elif voted and not prev and nxt and len({s for _, s in voted}) == 1:
                    row.update(proposed=nxt[0], how='camera', note='before the first placed file of its group')
                elif voted and prev and not nxt and len({s for _, s in voted}) == 1:
                    row.update(proposed=prev[-1], how='camera', note='after the last placed file of its group')
            if row['status'] != 'conflict':
                if a:
                    contra = [s for s in strong if s != a]
                    if a != 'none' and contra:
                        row.update(status='conflict', note=f'author chose {a} for the group but clips of {contra[0]} are placed in this file')
                    elif a == 'none':
                        row.update(status='confirmed', signer='none', note='author: not usable')
                    else:
                        row.update(status='confirmed', signer=a)
                elif row['proposed']:
                    row['status'] = 'proposed'
            out.append(row)
    out.sort(key=lambda r: (r['group'], r['rid']))
    rc.write_csv(f'{rc.W}/signer/{school}.csv', out)
    c = collections.Counter(r['status'] for r in out)
    rc.log(f'{school}: {len(out)} files in {len(grp)} groups: {dict(c)}')
    return out


if __name__ == '__main__':
    run(sys.argv[1])
