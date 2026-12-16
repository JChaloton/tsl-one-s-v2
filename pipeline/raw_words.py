"""Step 1b: match the heard words of every original to its category's prompt list (rid-keyed, with checks).

usage: raw_words.py SCHOOL
Inputs: work/raw_asr/<rid>.json (raw_asr.py), work/gloss_thai.csv, the ledger.
Outputs:
  work/raw/words/<school>.csv        one row per heard word or voice segment:
     rid, cat, k, text, seg, start, end, gid, gloss_en, gloss_th, sim, gid2, sim2, kind, ambiguous, flags
     kind: word (sim >= 0.6) / uncertain (lower) / junk (chatter, or a flagged token) /
           inferred (a voice segment with no recognised word; the gloss between its neighbours, if exactly one fits:
                     a positional guess, so NEVER a label source on its own) / unheard (no guess)
     ambiguous: the best and second-best gloss of the category are within AMBIG of each other (similar-sounding
                glosses, e.g. short words): never automatic
  work/raw/words/<school>_files.csv  one row per original: rid, folder_cat, cat, cat_source, n_tokens, n_word,
     own_hits, best_other_cat, other_hits, flag
     cat_source: folder / proposed (a file outside a category folder: the category whose list fits its words best)
     flag: wrong_category? (another category's list fits clearly better: the file may be in the wrong folder),
           no_words, stale_asr (transcript made from a different version of the original), no_category
The word-to-gloss alignment is the one of raw_match.py (monotonic, skips / repeats / junk allowed), except where
recording_order.py says a school announced a category in no fixed order (e.g. Provinces by region at Chonburi and
Setsatian): there each word gets its best gloss on its own (>= MINSIM) and no gloss is inferred from its neighbours.
"""
import collections, csv, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import raw_common as rc
from raw_match import norm, sim, to_speech, align, MINSIM
from raw_asr import ASR_VERSION, MODEL, out_path as asr_path
import recording_order

WORD, AMBIG = 0.6, 0.12


def gloss_lists():
    G = list(csv.DictReader(open(f'{rc.H}/work/gloss_thai.csv', encoding='utf-8')))
    by = collections.defaultdict(list)
    for g in G:
        g['forms'] = [norm(x) for x in [g['thai']] + [a for a in g['alt_thai'].split('|') if a] if norm(x)]
        by[g['category']].append(g)
    return by


def hits(toks, gl):
    return sum(1 for t in toks if not t['flags'] and max((sim(norm(t['text']), g['forms']) for g in gl), default=0) >= 0.75)


def match_file(d, gl, ordered=True):
    toks = d['tokens']
    gpos = {g['gid']: i for i, g in enumerate(gl)}
    S = [[0.0 if t['flags'] else sim(norm(t['text']), g['forms']) for g in gl] for t in toks]
    hint = [h for h in re.findall(r'(?<=_)(\d{4})(?=[_.-])', d['file']) if h in gpos]
    if hint and len(toks) <= 2:                        # retake file named with its gloss ID by the author
        for s in S:
            s[gpos[hint[-1]]] = max(s[gpos[hint[-1]]], 0.8)
    if ordered:
        a = align(S, None) if toks else []
    else:                                              # no order assumed: each word on its own
        a = [max(range(len(gl)), key=lambda j: s[j]) if max(s) >= MINSIM else -1 for s in S]
    sp = d.get('speech', [])
    seg = to_speech(toks, sp) if toks else []
    rows = []
    for k, (t, gi) in enumerate(zip(toks, a)):
        g = gl[gi] if gi >= 0 else None
        j = seg[k]
        others = sorted((x for x in range(len(gl)) if x != gi), key=lambda x: -S[k][x])
        g2 = gl[others[0]] if g is not None and others else None       # the closest other gloss
        s2 = S[k][gpos[g2['gid']]] if g2 is not None else ''
        kind = ('word' if S[k][gi] >= WORD else 'uncertain') if g else 'junk'
        rows.append(dict(k=k, text=t['text'], seg=j if j is not None else '',
                         start=sp[j][0] if j is not None else t['start'], end=sp[j][1] if j is not None else t['end'],
                         gid=g['gid'] if g else '', gloss_en=g['english'] if g else '', gloss_th=g['thai'] if g else '',
                         sim=round(S[k][gi], 2) if g else '', gid2=g2['gid'] if g2 is not None else '',
                         sim2=round(s2, 2) if s2 != '' else '', kind=kind,
                         ambiguous=int(bool(g) and s2 != '' and S[k][gi] - s2 < AMBIG),
                         flags='|'.join(t['flags'])))
    have = {r['seg'] for r in rows if r['seg'] != '' and r['kind'] != 'junk'}
    for j, (a0, b0) in enumerate(sp):
        if j in have:
            continue
        prev = [r for r in rows if r['seg'] != '' and r['seg'] < j and r['gid']]
        nxt = [r for r in rows if r['seg'] != '' and r['seg'] > j and r['gid']]
        gid = ''
        if ordered and prev and nxt and gpos[nxt[0]['gid']] - gpos[prev[-1]['gid']] == 2:
            gid = gl[gpos[prev[-1]['gid']] + 1]['gid']
        g = gl[gpos[gid]] if gid else None
        txt = ' '.join(r['text'] for r in rows if r['seg'] == j)
        rows.append(dict(k='', text=txt, seg=j, start=a0, end=b0, gid=gid, gloss_en=g['english'] if g else '',
                         gloss_th=g['thai'] if g else '', sim='', gid2='', sim2='', kind='inferred' if gid else 'unheard',
                         ambiguous=0, flags=''))
    rows.sort(key=lambda r: (float(r['start']), str(r['k'])))
    return rows


if __name__ == '__main__':
    school = sys.argv[1]
    L = rc.load_ledger()
    by = gloss_lists()
    out, files = [], []
    for led in sorted((r for r in L.values() if r['school'] == school and r['use'] == '1'), key=lambda r: r['rid']):
        rid = led['rid']
        p = asr_path(rid)
        if not os.path.exists(p):
            continue
        d = json.load(open(p, encoding='utf-8'))
        fr = dict(rid=rid, folder_cat=led['cat'], cat='', cat_source='', n_tokens=len(d['tokens']), n_word=0,
                  own_hits=0, best_other_cat='', other_hits=0, flag='')
        if (d.get('asr_version') != ASR_VERSION or d.get('model') != MODEL or str(d.get('size')) != led['size']
                or str(d.get('mtime')) != led['mtime']):
            fr['flag'] = 'stale_asr'; files.append(fr); continue
        toks = d['tokens']
        score = {c: hits(toks, gl) for c, gl in by.items()} if toks else {}
        best = sorted(score, key=lambda c: -score[c])
        cat = led['cat']
        if not cat:
            if best and score[best[0]] >= 2 and (len(best) < 2 or score[best[0]] >= 2 * max(1, score[best[1]])):
                cat, fr['cat_source'] = best[0], 'proposed'
            else:
                fr['flag'] = 'no_category'; files.append(fr); continue
        else:
            fr['cat_source'] = 'folder'
        fr['cat'] = cat
        fr['own_hits'] = score.get(cat, 0)
        oth = [c for c in best if c != cat]
        if oth:
            fr['best_other_cat'], fr['other_hits'] = oth[0], score[oth[0]]
            if score[oth[0]] >= 3 and score[oth[0]] >= 2 * max(1, score.get(cat, 0)):
                fr['flag'] = 'wrong_category?'
        if cat not in by:
            fr['flag'] = 'no gloss list for category ' + cat; files.append(fr); continue
        rows = match_file(d, by[cat], recording_order.ordered(school, cat)) if toks or d.get('speech') else []
        if not rows:
            fr['flag'] = fr['flag'] or 'no_words'
        fr['n_word'] = sum(r['kind'] == 'word' for r in rows)
        files.append(fr)
        out += [dict(rid=rid, cat=cat, **r) for r in rows]
    rc.write_csv(f'{rc.W}/words/{school}.csv', out,
                 ['rid', 'cat', 'k', 'text', 'seg', 'start', 'end', 'gid', 'gloss_en', 'gloss_th', 'sim', 'gid2', 'sim2',
                  'kind', 'ambiguous', 'flags'])
    rc.write_csv(f'{rc.W}/words/{school}_files.csv', files,
                 ['rid', 'folder_cat', 'cat', 'cat_source', 'n_tokens', 'n_word', 'own_hits', 'best_other_cat', 'other_hits', 'flag'])
    c = collections.Counter(r['kind'] for r in out)
    rc.log(f'{school}: {len(files)} files, {len(out)} rows: {dict(c)}; ambiguous {sum(r["ambiguous"] for r in out)}; '
           f'file flags {dict(collections.Counter(f["flag"] for f in files if f["flag"]))}')
