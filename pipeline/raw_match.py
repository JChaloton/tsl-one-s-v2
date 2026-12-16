"""Match the transcribed words of each original recording to the category's prompt list (in order).

usage: raw_match.py SCHOOL CATEGORY_FOLDER [...]
Reads work/raw_asr/<school>/<cat>/*.json and work/gloss_thai.csv; writes
work/raw_match/<school>/<cat>.csv with one row per heard word:
  file, k, text, start, end, gid, gloss_en, gloss_th, sim, kind
  kind: word (matched, similarity >= 0.6) / uncertain (matched, lower similarity) / junk (chatter) /
        unheard (a speech segment with no recognised word; gid filled when exactly one gloss fits between its neighbours)
  start/end: the voice-activity segment the word belongs to (Whisper's own word times are unreliable for Thai)
A monotonic alignment per file: words follow the prompt order; glosses may be skipped (missed by the recogniser
or not recorded in this file), a gloss may be repeated (re-take), and a word may be junk. Similarity is computed
on normalised Thai (polite particles ครับ/ค่ะ, 'แล้วก็' and tone marks removed). A file name with a gloss ID
(e.g. IMG_0086_0916_720p.mp4) is used as a strong hint for single-word re-take files.
"""
import csv, difflib, json, os, re, sys, glob, collections

H = os.path.expanduser('~/tsl-one-s-v2')
SKIP, REPEAT, JUNK, MINSIM = 0.03, 0.3, 0.55, 0.45
TONES = re.compile('[่-๋็์]')              # tone marks, mai taikhu, thanthakhat


# letters that sound the same are compared as one (Thai writes several sounds with more than one letter)
SOUND = str.maketrans({'ญ': 'ย', 'ศ': 'ส', 'ษ': 'ส', 'ซ': 'ส', 'ฐ': 'ท', 'ฑ': 'ท', 'ฒ': 'ท', 'ธ': 'ท', 'ถ': 'ท',
                       'ณ': 'น', 'ภ': 'พ', 'ผ': 'พ', 'ฎ': 'ด', 'ฏ': 'ต', 'ฆ': 'ค', 'ข': 'ค', 'ฬ': 'ล', 'ฮ': 'ห', 'ฝ': 'ฟ'})
FINAL = re.compile('(?<=[ก-ฮ])[ตทสจช](?=$|[ก-ฮ](?![ะ-ู]))')


def norm(t):
    t = re.sub(r'\s', '', t)
    t = re.sub(r'^(แล้วก็|แล้ว|ก็)', '', t)
    t = re.sub(r'(ครับ|คับ|ค่ะ|คะ|หรับ)$', '', t)
    t = re.sub('[ก-ฮ][ั-ู]?์', '', t)          # silent letter (with ์)
    t = re.sub('ห(?=[งญนมยรลว])', '', t)                                # leading ห (หญ้า = ญ้า)
    t = TONES.sub('', t).translate(SOUND)
    return FINAL.sub('ด', t)                                          # final t/s sounds -> ด


def sim(a, forms):
    return max(difflib.SequenceMatcher(None, a, f).ratio() for f in forms) if a else 0.0


def to_speech(toks, speech):
    """Assign words to voice-activity segments in order (monotonic). Each segment normally holds one announced word;
    a segment may hold several words (a word split in two) or none (a word the recogniser missed). Whisper's own
    times are only roughly right, so they are used as a soft cost. Returns a segment index per word."""
    n, m = len(toks), len(speech)
    if not m:
        return [None] * n
    mid = lambda t: (sum(c[0] for c in t['chars']) / len(t['chars'])) if t.get('chars') else (t['start'] + t['end']) / 2
    cost = [[abs(mid(t) - (a + b) / 2) / 5.0 for a, b in speech] for t in toks]
    INF = 1e9
    best = [[INF] * m for _ in range(n)]; back = [[0] * m for _ in range(n)]
    for j in range(m):
        best[0][j] = cost[0][j] + 0.0
    for i in range(1, n):
        for j in range(m):
            # same segment as the previous word (penalised) or a later one
            cands = [(best[i - 1][j] + 0.8, j)] + [(best[i - 1][k], k) for k in range(j)]
            b, k = min(cands)
            best[i][j] = b + cost[i][j]; back[i][j] = k
    j = min(range(m), key=lambda j: best[n - 1][j])
    out = [0] * n
    for i in range(n - 1, -1, -1):
        out[i] = j; j = back[i][j]
    return out


def align(S, P):
    """S: (n, m) similarities. Returns assignment (gloss index or -1)."""
    n, m = len(S), len(S[0])
    INF = 1e9
    best = [[INF] * (m + 1) for _ in range(n + 1)]; back = {}
    best[0][0] = 0.0
    for i in range(n):
        for j in range(m + 1):
            b = best[i][j]
            if b >= INF:
                continue
            # junk
            if b + JUNK < best[i + 1][j]:
                best[i + 1][j] = b + JUNK; back[(i + 1, j)] = (j, -1)
            # repeat of gloss j (j >= 1)
            if j >= 1 and S[i][j - 1] >= MINSIM:
                c = b + (1 - S[i][j - 1]) + REPEAT
                if c < best[i + 1][j]:
                    best[i + 1][j] = c; back[(i + 1, j)] = (j, j - 1)
            # next gloss j2 > j (skipping j2-j-1 glosses; free at the start of a file)
            for j2 in range(j + 1, m + 1):
                if S[i][j2 - 1] < MINSIM:
                    continue
                c = b + (1 - S[i][j2 - 1]) + (SKIP * (j2 - j - 1) if j > 0 else 0)
                if c < best[i + 1][j2]:
                    best[i + 1][j2] = c; back[(i + 1, j2)] = (j, j2 - 1)
    j = min(range(m + 1), key=lambda j: best[n][j])
    out = [-1] * n
    for i in range(n, 0, -1):
        pj, g = back[(i, j)]
        out[i - 1] = g; j = pj
    return out


if __name__ == '__main__':
    school, cats = sys.argv[1], sys.argv[2:]
    G = list(csv.DictReader(open(f'{H}/work/gloss_thai.csv')))
    os.makedirs(f'{H}/work/raw_match/{school}', exist_ok=True)
    for cat in cats:
        cid = cat.split('_')[0].zfill(2)
        gl = [g for g in G if g['category'] == cid]
        forms = [[norm(x) for x in [g['thai']] + [a for a in g['alt_thai'].split('|') if a]] for g in gl]
        gpos = {g['gid']: i for i, g in enumerate(gl)}
        rows = []
        for jf in sorted(glob.glob(f'{H}/work/raw_asr/{school}/{cat}/*.json')):
            d = json.load(open(jf)); toks = d['tokens']
            if not toks:
                continue
            S = [[sim(norm(t['text']), f) for f in forms] for t in toks]
            hint = [h for h in re.findall(r'(?<=_)(\d{4})(?=_)', d['file']) if h in gpos]
            if hint and len(toks) <= 2:
                for s in S:
                    s[gpos[hint[-1]]] = max(s[gpos[hint[-1]]], 0.8)
            a = align(S, None)
            sp = d.get('speech', [])
            seg = to_speech(toks, sp)
            frow = []
            for k, (t, gi) in enumerate(zip(toks, a)):
                g = gl[gi] if gi >= 0 else None
                j = seg[k]
                frow.append(dict(file=d['file'], k=k, text=t['text'], seg=j if j is not None else '',
                                 start=sp[j][0] if j is not None else t['start'], end=sp[j][1] if j is not None else t['end'],
                                 gid=g['gid'] if g else '', gloss_en=g['english'] if g else '', gloss_th=g['thai'] if g else '',
                                 sim=round(S[k][gi], 2) if g else '',
                                 kind=('word' if S[k][gi] >= 0.6 else 'uncertain') if g else 'junk'))
            # a segment holding two words that matched the same gloss (a word heard in two parts): keep the better one
            # speech segments with no word: an announcement the recogniser missed; label it when exactly one gloss
            # lies between its matched neighbours
            have = {r['seg'] for r in frow if r['seg'] != ''}
            for j, (a0, b0) in enumerate(sp):
                if j in have:
                    continue
                prev = [r for r in frow if r['seg'] != '' and r['seg'] < j and r['gid']]
                nxt = [r for r in frow if r['seg'] != '' and r['seg'] > j and r['gid']]
                gid = ''
                if prev and nxt and gpos[nxt[0]['gid']] - gpos[prev[-1]['gid']] == 2:
                    gid = gl[gpos[prev[-1]['gid']] + 1]['gid']
                g = gl[gpos[gid]] if gid else None
                frow.append(dict(file=d['file'], k='', text='', seg=j, start=a0, end=b0, gid=gid,
                                 gloss_en=g['english'] if g else '', gloss_th=g['thai'] if g else '', sim='',
                                 kind='unheard'))
            frow.sort(key=lambda r: (r['start'], str(r['k'])))
            rows += frow
        out = f'{H}/work/raw_match/{school}/{cat}.csv'
        with open(out, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        c = collections.Counter(r['kind'] for r in rows)
        print(f'{cat}: {len(rows)} rows, {c["word"]} matched, {c["uncertain"]} uncertain, {c["junk"]} junk, '
              f'{c["unheard"]} unheard ({sum(1 for r in rows if r["kind"] == "unheard" and r["gid"])} labelled from neighbours); '
              f'glosses heard: {len({r["gid"] for r in rows if r["gid"]})} of {len(gl)}')
