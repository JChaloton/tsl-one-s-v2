"""Step 0: inventory of every original recording, with the checks that must pass before any later step.

usage: raw_probe.py [--workers 6] [--school NAME ...]
Reads only file headers and HASH_BYTES at each end of every original (the originals are never changed; the
mount must be read-only). Restartable: results are cached in work/raw/probe_cache.jsonl, keyed by rid+size+mtime.

Outputs
  work/raw/ledger.csv        one row per original: rid, school, folder, cat, file, size, mtime, qhash, duration,
                             fps, r_fps, nb_frames, start_time, width, height, rotation, vcodec, has_audio,
                             a_channels, creation_time, dup_group, use, issues
  work/raw/probe_issues.csv  one row per issue: rid, issue, detail
'use' is 0 for files that must not be processed: excluded folders (work/raw/excluded_folders.csv), the second
and later copies of a duplicate group, unreadable files and non-video files.

Issues (each one is a reason a file cannot be processed automatically):
  unreadable, no_video, no_audio, vfr (avg and real frame rate differ), frames_vs_duration (header frame count
  does not fit duration x fps), start_offset (first frame not at 0), rotated, no_category (loose file),
  duplicate (same size + head/tail hash + duration as another file), duplicate_differs (same name and folder in an
  excluded duplicate folder but a different file), excluded_folder
"""
import argparse, collections, csv, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import raw_common as rc

CACHE = f'{rc.W}/probe_cache.jsonl'


def ffprobe(path):
    o = subprocess.run(['ffprobe', '-v', 'error', '-show_streams', '-show_format', '-of', 'json', path],
                       capture_output=True, text=True, timeout=600)
    return json.loads(o.stdout or '{}'), o.stderr.strip()[:300]


def rate(s):
    try:
        n, m = s.split('/')
        return float(n) / float(m) if float(m) else 0.0
    except Exception:
        return 0.0


def probe(rid):
    path = rc.g_path(rid)
    st = os.stat(path)
    rec = dict(rid=rid, size=st.st_size, mtime=int(st.st_mtime))
    try:
        rec['qhash'] = rc.quick_hash(path, st.st_size)
        d, err = ffprobe(path)
    except Exception as e:
        rec.update(error=f'{type(e).__name__}: {e}'[:300]); return rec
    v = [s for s in d.get('streams', []) if s.get('codec_type') == 'video']
    a = [s for s in d.get('streams', []) if s.get('codec_type') == 'audio']
    fmt = d.get('format', {})
    rec['error'] = err if not d else ''
    if v:
        s = v[0]
        rot = s.get('tags', {}).get('rotate', '')
        for sd in s.get('side_data_list', []) or []:
            if 'rotation' in sd:
                rot = str(sd['rotation'])
        rec.update(vcodec=s.get('codec_name', ''), width=s.get('width', 0), height=s.get('height', 0),
                   fps=round(rate(s.get('avg_frame_rate', '0/0')), 3), r_fps=round(rate(s.get('r_frame_rate', '0/0')), 3),
                   nb_frames=int(s.get('nb_frames', 0) or 0), start_time=float(s.get('start_time', 0) or 0),
                   rotation=rot)
    rec.update(duration=float(fmt.get('duration', 0) or 0), has_audio=int(bool(a)),
               a_channels=a[0].get('channels', 0) if a else 0,
               creation_time=fmt.get('tags', {}).get('creation_time', '') or
               (v[0].get('tags', {}).get('creation_time', '') if v else ''),
               n_video=len(v))
    return rec


def issues_of(r, folder):
    out = []
    if r.get('error') and not r.get('n_video'):
        return [('unreadable', r['error'])]
    if not r.get('n_video'):
        return [('no_video', '')]
    if not r.get('has_audio'):
        out.append(('no_audio', 'labels can come only from the pose; never automatic'))
    fps, rfps = r.get('fps', 0), r.get('r_fps', 0)
    field_rate = r.get('interlaced') and rfps and abs(rfps - 2 * fps) / rfps < 0.01    # interlaced: fields at 2x
    if fps and rfps and abs(fps - rfps) / rfps > 0.01 and not field_rate:
        out.append(('vfr', f'avg {fps} vs real {rfps} fps'))
    if fps and r.get('nb_frames') and r.get('duration'):
        exp = r['duration'] * fps
        if abs(r['nb_frames'] - exp) > max(3, 0.005 * exp):
            out.append(('frames_vs_duration', f"{r['nb_frames']} frames vs {exp:.0f} from duration"))
    if not r.get('nb_frames'):
        out.append(('frames_vs_duration', 'no frame count in the header'))
    if abs(r.get('start_time', 0)) > 0.05:       # handled: frames count from the first frame, sound is shifted (raw_asr)
        out.append(('start_offset', f"first frame at {r['start_time']} s (handled; informational)"))
    if r.get('interlaced'):
        out.append(('interlaced', 'interlaced video: pose quality to be checked against the G: copy before automatic use'))
    if r.get('rotation') not in ('', '0', None, 0):
        out.append(('rotated', str(r['rotation'])))
    if not folder:
        out.append(('no_category', 'file not in a category folder: category to be proposed from the words'))
    return out


def mark_duplicates(rows):
    """same recording in several places: same quick hash (size is part of it) and duration. The copy in a
    non-excluded folder, in a category folder, with the shortest path is kept; the others get 'duplicate'.
    A file of an excluded folder with no identical copy elsewhere gets 'duplicate_differs' (author decides)."""
    grp = collections.defaultdict(list)
    for r in rows:
        if r['qhash']:
            grp[(r['qhash'], r['duration'])].append(r)
    for k, (key, g) in enumerate(sorted(grp.items(), key=lambda kv: kv[1][0]['rid'])):
        if len(g) < 2:
            continue
        g.sort(key=lambda r: (any(i[0] == 'excluded_folder' for i in r['_iss']), not r['folder'], len(r['rid']), r['rid']))
        for j, r in enumerate(g):
            r['dup_group'] = f'D{k:04d}'
            if j:
                r['_iss'].append(('duplicate', f"same recording as {g[0]['rid']}"))
    kept = {(r['folder'], r['file']): r for r in rows if not any(i[0] == 'excluded_folder' for i in r['_iss'])}
    for r in rows:
        if any(i[0] == 'excluded_folder' for i in r['_iss']) and not any(i[0] == 'duplicate' for i in r['_iss']):
            twin = kept.get((r['folder'], r['file']))
            r['_iss'].append(('duplicate_differs', f"no identical copy elsewhere{'; same name differs: ' + twin['rid'] if twin else ''}; author to decide"))


E_FIELDS = dict(size='e_size', mtime='e_mtime', qhash='e_qhash', duration='e_duration', fps='e_fps', r_fps='e_r_fps',
                nb_frames='e_nb_frames', start_time='e_v_start', width='e_width', height='e_height', rotation='e_rotation',
                vcodec='e_vcodec', has_audio='e_has_audio', a_channels='e_a_channels', interlaced='e_interlaced',
                av_offset='e_av_offset')


def apply_e(rows, excl):
    """use the E: camera original where raw_source.py verified it (duration and picture); its own measurements
    replace the G: copy's, and its issues are checked again on those."""
    p = f'{rc.W}/e_map.csv'
    if not os.path.exists(p):
        return
    M = {m['rid']: m for m in csv.DictReader(open(p, encoding='utf-8'))}
    for r in rows:
        m = M.get(r['rid'])
        if not m or m['status'] != 'verified' or m['g_size'] != str(r['size']):
            continue
        st = os.stat(m['e_path'])
        if st.st_size != int(m['e_size']) or int(st.st_mtime) != int(m['e_mtime']):
            continue                                        # changed since raw_source.py: stay on G:
        for k, ek in E_FIELDS.items():
            r[k] = m[ek]
        r['src'], r['src_path'] = 'E', m['e_path']
        num = dict(fps=float(m['e_fps'] or 0), r_fps=float(m['e_r_fps'] or 0), nb_frames=int(m['e_nb_frames'] or 0),
                   duration=float(m['e_duration'] or 0), start_time=float(m['e_v_start'] or 0), rotation=m['e_rotation'],
                   has_audio=int(m['e_has_audio'] or 0), interlaced=int(m['e_interlaced'] or 0), n_video=1, error='')
        keep = [i for i in r['_iss'] if i[0] in ('excluded_folder', 'no_category')]
        r['_iss'] = keep + [i for i in issues_of(num, r['folder']) if i[0] != 'no_category']


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=6); ap.add_argument('--school', nargs='*', default=[])
    ap.add_argument('--ledger-only', action='store_true', help='rebuild the ledger from the probe cache and e_map.csv '
                    '(no reading of G:; use after raw_source.py)')
    a = ap.parse_args()
    rc.guard_readonly(); rc.guard_space()
    os.makedirs(rc.W, exist_ok=True)
    if not os.path.exists(rc.EXCLUDED):
        rc.write_csv(rc.EXCLUDED, [dict(folder='Sot_Chaiyaphum_720p', decided_by='default (pending author)',
                                        reason='older copy of 06-07.02.2025_Sot_Chaiyaphum_720p (354 of 356 files identical in the inventory)')])
    excl = rc.excluded()
    files = []
    for school in ([] if a.ledger_only else sorted(os.listdir(rc.RAW))):
        if a.school and school not in a.school:
            continue
        for dp, dn, fn in os.walk(os.path.join(rc.RAW, school)):
            dn.sort()
            for f in sorted(fn):
                files.append(rc.rid_of(os.path.join(dp, f)))
    cache = {}
    if os.path.exists(CACHE):
        for line in open(CACHE, encoding='utf-8'):
            try:
                r = json.loads(line); cache[r['rid']] = r
            except Exception:
                pass                                    # a half-written last line after a crash
    if a.ledger_only:
        files = sorted(cache)
    todo = []
    for rid in ([] if a.ledger_only else files):
        c = cache.get(rid)
        if not rid.lower().endswith(rc.VIDEO_EXT):
            continue
        st = os.stat(rc.g_path(rid))
        if not c or c['size'] != st.st_size or c['mtime'] != int(st.st_mtime):
            todo.append(rid)
    rc.log(f'{len(files)} files, {len(todo)} to probe')
    t0 = time.time()
    with open(CACHE, 'a', encoding='utf-8') as fh, ThreadPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(probe, todo), 1):
            cache[r['rid']] = r
            fh.write(json.dumps(r, ensure_ascii=False) + '\n'); fh.flush()
            if i % 100 == 0 or i == len(todo):
                rc.guard_space()
                el = time.time() - t0
                rc.log(f'{i}/{len(todo)} probed, {i / el:.1f}/s, eta {(len(todo) - i) / (i / el) / 60:.0f} min')
    if a.school:
        rc.log('probed into the cache only; the ledger is written by a run over all schools (duplicates span schools)')
        sys.exit(0)

    rows, issues = [], []
    for rid in files:
        school, folder, f = rc.parts(rid)
        if not rid.lower().endswith(rc.VIDEO_EXT):
            issues.append(dict(rid=rid, issue='not_video', detail='')); continue
        r = cache[rid]
        iss = issues_of(r, folder)
        top = rid.split('/')[0]
        if top in excl:
            iss.append(('excluded_folder', excl[top]['reason']))
        rows.append(dict(rid=rid, school=school, folder=folder, cat=rc.cat_id(folder), file=f, size=r['size'],
                         mtime=r['mtime'], qhash=r.get('qhash', ''), duration=r.get('duration', ''), fps=r.get('fps', ''),
                         r_fps=r.get('r_fps', ''), nb_frames=r.get('nb_frames', ''), start_time=r.get('start_time', ''),
                         width=r.get('width', ''), height=r.get('height', ''), rotation=r.get('rotation', ''),
                         vcodec=r.get('vcodec', ''), has_audio=r.get('has_audio', ''), a_channels=r.get('a_channels', ''),
                         creation_time=r.get('creation_time', ''), dup_group='', use=1, issues=''))
        rows[-1]['_iss'] = iss
        rows[-1].update(src='G', src_path=rc.g_path(rid), g_size=r['size'], g_mtime=r['mtime'], g_duration=r.get('duration', ''),
                         interlaced=0, av_offset='')
    apply_e(rows, excl)
    mark_duplicates(rows)
    BLOCK = {'unreadable', 'no_video', 'duplicate', 'excluded_folder'}
    for r in rows:
        iss = r.pop('_iss')
        r['use'] = 0 if any(i[0] in BLOCK for i in iss) else 1
        r['issues'] = ';'.join(sorted({i[0] for i in iss}))
        issues += [dict(rid=r['rid'], issue=i, detail=d) for i, d in iss]
    rc.write_csv(rc.LEDGER, rows)
    rc.write_csv(f'{rc.W}/probe_issues.csv', issues, ['rid', 'issue', 'detail'])
    c = collections.Counter(i['issue'] for i in issues)
    rc.log(f'ledger: {len(rows)} videos, {sum(r["use"] for r in rows)} to use; '
           f'{sum(float(r["duration"] or 0) for r in rows if r["use"]) / 3600:.1f} h of recording')
    rc.log('issues:', dict(c))
