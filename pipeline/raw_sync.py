"""Step 5b: find originals recorded at the same moment by different cameras (source B: a second microphone).

usage: raw_sync.py SCHOOL
Several cameras filmed several signers at once, so the same announcement is on each camera's sound track. Two
files of the same category are a pair when their sound envelopes line up: the cross-correlation peak is clear
(PEAK) and, after shifting by that offset, most voice segments of the shorter file meet a voice segment of the
other (SEG). The word heard by the other camera at the same moment is then an independent reading of the
announcement (a different microphone and a different transcript).
Two files of one camera series and date are never paired (one camera records one file at a time).
Camera clock check (added 2026-12-07; the full Chonburi run gave 23,842 sound pairs, median 18 partners per file:
an announcement every few seconds makes most envelopes of one category line up somewhere). A camera original on E:
keeps its recording time (mtime). For a true pair, start_b - (start_a - offset) is the difference between the two
camera clocks, which is the same for every true pair of those two cameras on one day. Per (camera series a,
camera series b, day) the densest CLOCK_TOL window of that difference is the clock skew; a pair is kept only when it
lies within CLOCK_TOL of it and the window holds at least CLOCK_MIN pairs. Files without a camera clock (only a G:
copy, whose mtime is the copy time) get no pair: no second microphone means a new cut goes to review.
Prompt order is NOT used here: two signers recorded one after the other with the same word list are not paired,
because their sound does not line up.

Output work/raw/sync/<school>.csv: rid_a, rid_b, offset_s (time in b = time in a + offset), peak, seg_match
"""
import collections, csv, json, os, sys
import numpy as np
from scipy.signal import fftconvolve
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import raw_common as rc
from raw_signer import group_of
from raw_asr import out_path as asr_path, wav_path

RATE = 50                      # envelope samples per second
PEAK, SEG = 0.45, 0.7
CLOCK_TOL, CLOCK_MIN = 3.0, 3   # s; pairs needed to trust a skew


def envelope(wav):
    import wave
    w = wave.open(wav)
    a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32)
    hop = 16000 // RATE
    n = len(a) // hop
    e = np.log1p(np.sqrt((a[:n * hop].reshape(n, hop) ** 2).mean(1)))
    return (e - e.mean()) / (e.std() + 1e-6)


def xcorr(a, b):
    """Pearson correlation of b against a at every lag, over the overlap only (so a short overlap cannot score
    above 1 or win by its size); -> (offset in samples: b[t + off] ~ a[t], peak). Lags with < 5 s overlap are ignored."""
    one_a, one_b = np.ones(len(a)), np.ones(len(b))
    conv = lambda x, y: fftconvolve(x, y[::-1], 'full')
    n = np.rint(conv(one_b, one_a))
    sab = conv(b, a); sa = conv(one_b, a); sb = conv(b, one_a)
    saa = conv(one_b, a * a); sbb = conv(b * b, one_a)
    nn = np.maximum(n, 1)
    cov = sab / nn - sa / nn * sb / nn
    va = np.maximum(saa / nn - (sa / nn) ** 2, 1e-9); vb = np.maximum(sbb / nn - (sb / nn) ** 2, 1e-9)
    c = cov / np.sqrt(va * vb)
    c[n < RATE * 5] = -1
    k = int(np.argmax(c))
    return k - (len(a) - 1), float(c[k])


def series(led):
    return group_of(led)[0].split('|')[1]


def clock_filter(cands, L):
    """keep pairs whose camera-clock difference agrees with the other pairs of those two cameras on that day."""
    import time
    by = collections.defaultdict(list)
    for c in cands:
        a, b = L[c['rid_a']], L[c['rid_b']]
        if a.get('src') != 'E' or b.get('src') != 'E':
            continue                                  # no camera clock
        sk = (int(b['mtime']) - float(b['duration'])) - (int(a['mtime']) - float(a['duration']) - c['offset_s'])
        sa, sb = series(a), series(b)
        if (sa, c['rid_a']) > (sb, c['rid_b']):
            sa, sb, sk = sb, sa, -sk
        day = time.strftime('%Y%m%d', time.localtime(int(a['mtime'])))
        c['skew'] = sk
        by[(sa, sb, day)].append(c)
    out = []
    for k, cs in by.items():
        v = np.sort([c['skew'] for c in cs])
        j = np.searchsorted(v, v + 2 * CLOCK_TOL, side='right') - np.arange(len(v))
        i = int(np.argmax(j))
        if j[i] < CLOCK_MIN:
            continue
        mode = float(np.median(v[i:i + j[i]]))
        for c in cs:
            if abs(c['skew'] - mode) <= CLOCK_TOL:
                c['clock_skew'] = round(mode, 1); c['skew'] = round(c['skew'], 1); out.append(c)
    return out


def seg_match(sa, sb, off):
    if not sa or not sb:
        return 0.0
    short, other, o = (sa, sb, off) if len(sa) <= len(sb) else (sb, sa, -off)
    hit = sum(1 for s, e in short if any(abs((s + o) - s2) < 0.4 for s2, _ in other))
    return hit / len(short)


if __name__ == '__main__':
    school = sys.argv[1]
    L = rc.load_ledger()
    by = collections.defaultdict(list)
    for r in L.values():
        if r['school'] == school and r['use'] == '1' and r['has_audio'] == '1' and os.path.exists(wav_path(r['rid'])):
            by[r['cat']].append(r['rid'])
    out = []
    for cat, rids in sorted(by.items()):
        env = {rid: envelope(wav_path(rid)) for rid in rids}
        sp = {rid: json.load(open(asr_path(rid), encoding='utf-8')).get('speech', []) for rid in rids}   # video clock
        for i, a in enumerate(rids):
            for b in rids[i + 1:]:
                if len(env[a]) < RATE * 5 or len(env[b]) < RATE * 5:
                    continue
                if group_of(L[a])[0] == group_of(L[b])[0] and group_of(L[a])[0].split('|')[1] != 'nocam':
                    continue                         # one camera cannot record two files at the same moment
                k, pk = xcorr(env[a], env[b])
                if pk < PEAK:
                    continue
                av = lambda r: json.load(open(asr_path(r), encoding='utf-8')).get('av_offset', 0.0)
                off = k / RATE + av(b) - av(a)       # envelopes are on the audio clock; offsets on the video clock
                sm = seg_match(sp[a], sp[b], off)
                if sm >= SEG:
                    out.append(dict(rid_a=a, rid_b=b, offset_s=round(off, 2), peak=round(pk, 3), seg_match=round(sm, 2)))
    n_sound = len(out)
    out = clock_filter(out, L)
    rc.write_csv(f'{rc.W}/sync/{school}.csv', out, ['rid_a', 'rid_b', 'offset_s', 'peak', 'seg_match', 'skew', 'clock_skew'])
    rc.log(f'{school}: {n_sound} pairs by sound, {len(out)} also agree with the camera clocks')
