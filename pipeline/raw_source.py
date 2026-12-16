"""Match the camera originals on E: to the 720p copies on G:, and verify each match twice before E: is used.

usage: raw_source.py [SCHOOL ...]          (G: school folder names; default: all)
E: (mounted read-only at /mnt/e) holds the author's own camera files. They are only read; every script refuses
to run unless both E: and G: are on read-only mounts.

Matching (never by folder number: in E:/Sot Songkhla the folders are numbered differently, e.g. '8 คำสันธาน',
'9 เครือญาติ', while family is category 08 everywhere else):
  1 file stem: 'IMG_0084_720p.mp4' (G:) <-> 'IMG_0084.MOV' (E:), case-insensitive, '_720p' and inner extensions removed
  2 each E: folder gets the G: category that most of its matched files have (table: work/raw/e_folders.csv);
    a stem found several times in a school is resolved with this folder category, else it stays unmatched
Verification (all must pass, else the G: copy stays the source):
  duration   E: and G: durations differ by <= max(0.15 s, 3 frames)
  picture    frames at 25%, 50% and 75% of the file, 32x18 grey, correlation >= PIC on all three
  sound      up to 60 s of the sound track from the middle of the file, loudness envelope at 50 Hz, correlation
             >= SND within +-0.5 s (a fixed camera films the same room in every file, so pictures of two different
             recordings can look alike; the sound of two recordings cannot). A file pair without sound on both
             sides is 'no_sound_check' and stays on G:.
Each E: file is probed: size, mtime, quick hash, video/audio start times, fps, interlacing, rotation, and the frame
count (counted by decoding when the header has none or the file is interlaced: AVCHD .MTS counts fields as packets).
Outputs
  work/raw/e_map.csv      one row per G: original: rid, status (verified / duration_differs / picture_differs /
                          not_found / ambiguous / category_differs), e_path and the E: file's measurements
  work/raw/e_only.csv     E: videos that match no G: original (possibly recordings that never reached G:)
  work/raw/e_folders.csv  E: folder -> category, with how many files support it
"""
import collections, csv, json, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import raw_common as rc

E = os.environ.get('RAW_E', '/mnt/e')
SCHOOL_E = {'03.03.2025_Sot_Phang-nga_720p': 'Sot Phangnga', '06-07.02.2025_Sot_Chaiyaphum_720p': 'Sot Chaiyaphum',
            '10022025_Sot_Prachinburi_720p': 'Sot Prachinburi', '13.01.2025_Sot_Chon_720p': 'Sot Chon',
            '15.01.2025_Setsatian': 'Sot Setsatian', '21012025_Sot_Khon_Kaen_Converted': 'Sot Khon Kaen',
            '24022025_Sot_Nakhonsri_720p': 'Sot Nakhonsri', '26022025_Sot_Songkhla_720p': 'Sot Songkhla',
            'From Broken SD card Songkhla': 'Sot Songkhla', '30-31.01.2025_Sot_Tak': 'Sot Tak'}
PIC = 0.85
SND = 0.95                  # true pairs measured 0.98-1.00; wrong short pairs up to 0.82
OUT = f'{rc.W}/e_map.csv'


def stem(name):
    s = name
    while True:
        b, e = os.path.splitext(s)
        if e.lower() in ('.mp4', '.mov', '.mts', '.m4v', '.avi') and b:
            s = b
        else:
            break
    return re.sub(r'_720p$', '', s, flags=re.I).lower()


def ffjson(args, timeout=900):
    r = subprocess.run(['ffprobe', '-v', 'error'] + args + ['-of', 'json'], capture_output=True, text=True, timeout=timeout)
    return json.loads(r.stdout or '{}')


def rate(s):
    try:
        n, m = s.split('/'); return float(n) / float(m) if float(m) else 0.0
    except Exception:
        return 0.0


def probe_e(path):
    st = os.stat(path)
    d = ffjson(['-show_streams', '-show_format', path])
    v = [s for s in d.get('streams', []) if s.get('codec_type') == 'video']
    a = [s for s in d.get('streams', []) if s.get('codec_type') == 'audio']
    r = dict(e_path=path, e_size=st.st_size, e_mtime=int(st.st_mtime), e_qhash=rc.quick_hash(path, st.st_size),
             e_duration=float(d.get('format', {}).get('duration', 0) or 0), e_has_audio=int(bool(a)),
             e_a_channels=a[0].get('channels', 0) if a else 0, e_a_start=float(a[0].get('start_time', 0) or 0) if a else '')
    if not v:
        return dict(r, e_error='no video stream')
    s = v[0]
    rot = s.get('tags', {}).get('rotate', '')
    for sd in s.get('side_data_list', []) or []:
        if 'rotation' in sd:
            rot = str(sd['rotation'])
    inter = s.get('field_order', 'unknown') not in ('progressive', 'unknown', '')
    nb = int(s.get('nb_frames', 0) or 0)
    how = 'header'
    if not nb or inter:
        c = ffjson(['-select_streams', 'v:0', '-count_frames', '-show_entries', 'stream=nb_read_frames', path], timeout=3600)
        nb = int((c.get('streams') or [{}])[0].get('nb_read_frames', 0) or 0); how = 'decoded'
    r.update(e_vcodec=s.get('codec_name', ''), e_width=s.get('width', 0), e_height=s.get('height', 0),
             e_fps=round(rate(s.get('avg_frame_rate', '0/0')), 3), e_r_fps=round(rate(s.get('r_frame_rate', '0/0')), 3),
             e_nb_frames=nb, e_frames_how=how, e_v_start=float(s.get('start_time', 0) or 0), e_rotation=rot,
             e_interlaced=int(inter), e_error='')
    r['e_av_offset'] = round(r['e_a_start'] - r['e_v_start'], 4) if a else ''
    return r


def thumbs(path, dur):
    out = []
    for frac in (0.25, 0.5, 0.75):
        p = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{dur * frac:.3f}', '-i', path, '-frames:v', '1',
                            '-vf', 'scale=32:18,format=gray', '-f', 'rawvideo', '-'], capture_output=True, timeout=300)
        b = np.frombuffer(p.stdout, np.uint8)
        out.append(b.astype(np.float32) if len(b) == 32 * 18 else None)
    return out


def sound_env(path, t0, dur):
    p = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{t0:.3f}', '-i', path, '-t', f'{dur:.3f}', '-vn', '-ac', '1',
                        '-ar', '16000', '-f', 's16le', '-'], capture_output=True, timeout=600)
    a = np.frombuffer(p.stdout, np.int16).astype(np.float32)
    hop = 320; n = len(a) // hop
    if n < 50:
        return None
    e = np.log1p(np.sqrt((a[:n * hop].reshape(n, hop) ** 2).mean(1)))
    return (e - e.mean()) / (e.std() + 1e-6)


def sound_corr(pg, pe, dur):
    """best correlation of the two sound envelopes within +-0.5 s (25 samples)"""
    d = min(60.0, dur)
    a, b = sound_env(pg, max(0.0, dur / 2 - d / 2), d), sound_env(pe, max(0.0, dur / 2 - d / 2), d)
    if a is None or b is None or a.std() < 0.1 or b.std() < 0.1:
        return None
    best = -1.0
    for k in range(-25, 26):
        x, y = (a[k:], b) if k >= 0 else (a, b[-k:])
        m = min(len(x), len(y))
        if m >= 50:
            best = max(best, float(np.corrcoef(x[:m], y[:m])[0, 1]))
    return best


def corr(a, b):
    if a is None or b is None or a.std() < 1 or b.std() < 1:
        return -1.0
    return float(np.corrcoef(a, b)[0, 1])


def verify(job):
    g, e = job
    gdur, edur = float(g.get('g_duration') or g['duration'] or 0), e['e_duration']   # the G: copy's own duration
    fps = float(g['fps'] or 30) or 30
    tol = max(0.15, 3 / fps)
    if abs(gdur - edur) > tol:
        return dict(status='duration_differs', dur_diff=round(edur - gdur, 3), pic='', snd='')
    try:
        tg, te = thumbs(rc.g_path(g['rid']), gdur), thumbs(e['e_path'], edur)
    except Exception as x:
        return dict(status='picture_differs', dur_diff=round(edur - gdur, 3), pic=f'error {x}'[:60], snd='')
    cs = [corr(a, b) for a, b in zip(tg, te)]
    pic = '/'.join(f'{c:.2f}' for c in cs)
    if min(cs) < PIC:
        return dict(status='picture_differs', dur_diff=round(edur - gdur, 3), pic=pic, snd='')
    try:
        sc = sound_corr(rc.g_path(g['rid']), e['e_path'], gdur)
    except Exception:
        sc = None
    if sc is None:
        return dict(status='no_sound_check', dur_diff=round(edur - gdur, 3), pic=pic, snd='')
    return dict(status='verified' if sc >= SND else 'sound_differs', dur_diff=round(edur - gdur, 3), pic=pic, snd=f'{sc:.2f}')


if __name__ == '__main__':
    rc.guard_readonly(); rc.guard_readonly(E); rc.guard_space()
    L = rc.load_ledger()
    schools = sys.argv[1:] or sorted({r['school'] for r in L.values()})
    old = {r['rid']: r for r in csv.DictReader(open(OUT, encoding='utf-8'))} if os.path.exists(OUT) else {}
    rows, only, folders = [], [], []
    for es in sorted({SCHOOL_E[s] for s in schools if s in SCHOOL_E}):
        gsch = [s for s, x in SCHOOL_E.items() if x == es]
        G = [r for r in L.values() if r['school'] in gsch and r['use'] == '1']
        ef = []
        for dp, dn, fn in os.walk(os.path.join(E, es)):
            for f in fn:
                if f.lower().endswith(('.mp4', '.mov', '.mts', '.m4v', '.avi')):
                    ef.append(os.path.join(dp, f))
        rc.log(f'{es}: {len(ef)} videos on E:, {len(G)} originals on G: ({", ".join(gsch)})')
        with ThreadPoolExecutor(4) as ex:
            EP = list(ex.map(probe_e, sorted(ef)))
        bystem = collections.defaultdict(list)
        for e in EP:
            bystem[stem(os.path.basename(e['e_path']))].append(e)
        # E: folder -> G: category, from files whose stem is unique on both sides
        gstem = collections.defaultdict(list)
        for g in G:
            gstem[stem(g['file'])].append(g)
        votes = collections.defaultdict(collections.Counter)
        for k, es_ in bystem.items():
            if len(es_) == 1 and len(gstem.get(k, [])) == 1:
                votes[os.path.dirname(es_[0]['e_path'])][gstem[k][0]['cat']] += 1
        fcat = {}
        for fd, c in votes.items():
            (cat, n), *rest = c.most_common()
            fcat[fd] = cat
            folders.append(dict(e_folder=fd, cat=cat, n=n, others=' '.join(f'{k}:{v}' for k, v in rest),
                                clear=int(not rest or n >= 5 * rest[0][1])))
        used = set()
        jobs = []
        for g in sorted(G, key=lambda r: r['rid']):
            cands = bystem.get(stem(g['file']), [])
            if len(cands) > 1:
                cands = [e for e in cands if fcat.get(os.path.dirname(e['e_path'])) == g['cat']]
            row = dict(rid=g['rid'], status='', dur_diff='', pic='', snd='', e_folder_cat='')
            if not cands:
                row['status'] = 'not_found'; rows.append(row); continue
            if len(cands) > 1:
                row['status'] = 'ambiguous'; rows.append(row); continue
            e = cands[0]; used.add(e['e_path'])
            row.update(e); row['e_folder_cat'] = fcat.get(os.path.dirname(e['e_path']), '')
            if e.get('e_error'):
                row['status'] = 'unreadable'; rows.append(row); continue
            if row['e_folder_cat'] and g['cat'] and row['e_folder_cat'] != g['cat']:
                row['status'] = 'category_differs'; rows.append(row); continue
            o = old.get(g['rid'])
            if o and o['status'] == 'verified' and o.get('snd') and o.get('e_path') == e['e_path'] and o.get('e_size') == str(e['e_size']) \
                    and o.get('e_mtime') == str(e['e_mtime']) and o.get('g_size') == g.get('g_size', g['size']):
                row.update(status='verified', dur_diff=o['dur_diff'], pic=o['pic'], snd=o['snd'])
                rows.append(row); continue
            jobs.append((g, row))
        rc.log(f'  {len(jobs)} matches to verify (duration + picture)')
        with ThreadPoolExecutor(4) as ex:
            for i, ((g, row), v) in enumerate(zip(jobs, ex.map(verify, [(g, row) for g, row in jobs])), 1):
                row.update(v); rows.append(row)
                if i % 50 == 0:
                    rc.guard_space()                 # G: reads fill the Google Drive cache on C:
                    rc.log(f'  {i}/{len(jobs)} verified')
        for e in EP:
            if e['e_path'] not in used:
                only.append(dict(e_school=es, e_path=e['e_path'], duration=e['e_duration'], error=e.get('e_error', '')))
    for r in rows:
        r['g_size'] = L[r['rid']].get('g_size') or L[r['rid']]['size']
    keep = [r for r in old.values() if L.get(r['rid'], {}).get('school') not in schools]
    rows = keep + rows
    fields = ['rid', 'status', 'dur_diff', 'pic', 'snd', 'e_folder_cat', 'g_size', 'e_path', 'e_size', 'e_mtime', 'e_qhash', 'e_duration',
              'e_has_audio', 'e_a_channels', 'e_a_start', 'e_vcodec', 'e_width', 'e_height', 'e_fps', 'e_r_fps', 'e_nb_frames',
              'e_frames_how', 'e_v_start', 'e_rotation', 'e_interlaced', 'e_error', 'e_av_offset']
    rc.write_csv(OUT, [{k: r.get(k, '') for k in fields} for r in rows], fields)
    rc.write_csv(f'{rc.W}/e_only.csv', only, ['e_school', 'e_path', 'duration', 'error'])
    rc.write_csv(f'{rc.W}/e_folders.csv', folders, ['e_folder', 'cat', 'n', 'others', 'clear'])
    c = collections.Counter(r['status'] for r in rows if L[r['rid']]['school'] in schools)
    rc.log(f'E: matches: {dict(c)}; E: videos matching nothing on G: {len(only)}; '
           f'unclear E: folders {sum(1 for f in folders if not f["clear"])}')
