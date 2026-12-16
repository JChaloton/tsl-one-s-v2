"""Originals page (review/originals.html): review of cuts from the original recordings. Served by serve.py.

Writes only: review/raw_decisions.csv (appended; the latest row per slot counts) and work/raw/signer_decisions.csv
(appended; the latest row per group or file counts). The originals are only read.

Previews: a window of an original (with its sound, so the announcement can be heard) is cut by FRAME NUMBER with
ffmpeg's select filter, i.e. counted by decoding from the start exactly as the pose was extracted, so frame k of the
page is frame k of the pose. The preview is checked before use: its frame count must equal the window length.

A save is refused when: the page is from an older version; the items were rebuilt since the page loaded; the
original changed since it was probed; the cut is outside the window or shorter than MIN_LEN; the gloss is not in
the item's category; the cut was not watched (70% of its frames) or the announcement was not heard; 'wrong sign'
is given for a slot that is not a first take.
"""
import csv, hashlib, json, os, re, subprocess, sys, threading, time

H = os.path.expanduser('~/tsl-one-s-v2')
R = f'{H}/review'
sys.path.insert(0, f'{H}/pipeline')
import raw_common as rc

ITEMS = f'{rc.W}/review_items.json'
OUTD = os.environ.get('REVIEW_OUT_DIR', R)
DEC = f'{OUTD}/raw_decisions.csv'
SDEC = os.environ.get('REVIEW_SIGNER_DEC', f'{rc.W}/signer_decisions.csv')
CACHE = f'{R}/cache_raw'
FIELDS = ['time', 'reviewer', 'slot', 'rid', 'cat', 'choice', 'start_f', 'end_f', 'note', 'built', 'sig', 'page']
SFIELDS = ['time', 'reviewer', 'group', 'signer', 'note']
CHOICES = {'junk', 'unsure', 'wrong_sign', 'not_signer', 'several'}
MIN_LEN = 6
lock = threading.Lock()
os.makedirs(CACHE, exist_ok=True)
_c = {}
_ledger = {}


def items():
    m = os.path.getmtime(ITEMS) if os.path.exists(ITEMS) else 0
    if _c.get('m') != m:
        d = json.load(open(ITEMS, encoding='utf-8')) if m else dict(built='', items=[], glossbook={}, signer_groups=[])
        _c.update(m=m, d=d, by={it['id']: it for it in d['items']})
    return _c['d'], _c['by']


def ledger():
    m = os.path.getmtime(rc.LEDGER)
    if _ledger.get('m') != m:
        _ledger.update(m=m, L=rc.load_ledger())
    return _ledger['L']


def page_version():
    return hashlib.sha1(open(f'{R}/originals.html', 'rb').read()).hexdigest()[:10]


def latest(path, key):
    out = {}
    if os.path.exists(path):
        for r in csv.DictReader(open(path, encoding='utf-8')):
            out[r[key]] = r
    return out


def frames_of(f):
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-count_frames', '-show_entries',
                        'stream=nb_read_frames,start_time', '-of', 'json', f], capture_output=True, text=True, timeout=120)
    s = json.loads(r.stdout or '{}').get('streams', [{}])[0]
    return int(s.get('nb_read_frames') or -1), float(s.get('start_time') or 0)


def preview(slot):
    """-> (path, None) or (None, error). The window [a0, b0) of the item's original, 360p, with sound."""
    d, by = items()
    it = by.get(slot)
    if not it:
        return None, 'no such item'
    rid, a0, b0, fps = it['rid'], int(it['a0']), int(it['b0']), float(it['fps'])
    L = ledger()
    try:
        rc.check_source(rid, L)
    except SystemExit as e:
        return None, str(e)
    key = hashlib.sha1(f"{rid}|{a0}|{b0}|{L[rid]['size']}|{L[rid]['mtime']}".encode()).hexdigest()[:20]
    dst = f'{CACHE}/{key}.mp4'
    if os.path.exists(dst) and os.path.exists(dst + '.ok'):
        return dst, None
    tmp = dst + '.part.mp4'
    src = rc.path_of(rid)
    vf = f"select='between(n\\,{a0}\\,{b0 - 1})',setpts=N/({fps})/TB,scale=-2:360"
    # sound: its own clock starts at its first sample; video time t is audio time t - av (raw_asr.av_offset)
    from raw_asr import av_offset
    lead = a0 / fps - av_offset(src)
    dur = (b0 - a0) / fps
    if lead >= 0:
        af = f'asetpts=PTS-STARTPTS,atrim=start={lead:.4f}:end={lead + dur:.4f},asetpts=PTS-STARTPTS'
    else:                                               # the window starts before the first sound sample: pad with silence
        ms = int(round(-lead * 1000)); ch = max(1, int(L[rid].get('a_channels') or 2))
        af = f"asetpts=PTS-STARTPTS,adelay={'|'.join([str(ms)] * ch)},atrim=start=0:end={dur:.4f},asetpts=PTS-STARTPTS"
    cmd = ['ffmpeg', '-v', 'error', '-y', '-i', src, '-vf', vf, '-vsync', 'passthrough', '-c:v', 'libx264',
           '-preset', 'veryfast', '-crf', '26', '-g', '10', '-movflags', '+faststart']
    cmd += ['-af', af, '-c:a', 'aac', '-b:a', '96k'] if L[rid]['has_audio'] == '1' else ['-an']
    r = subprocess.run(cmd + [tmp], capture_output=True, text=True)
    if r.returncode or not os.path.exists(tmp):
        return None, 'preview failed: ' + r.stderr[-300:]
    n, st = frames_of(tmp)
    if n != b0 - a0 or abs(st) > 0.001:
        os.remove(tmp)
        return None, f'preview check failed: {n} frames for a window of {b0 - a0}, start {st:.3f} s: frame numbers would be wrong'
    os.replace(tmp, dst); open(dst + '.ok', 'w').close()
    return dst, None


def api_items():
    d, by = items()
    dec = latest(DEC, 'slot')
    return dict(built=d['built'], glossbook=d['glossbook'], items=d['items'], decisions=dec,
                signer_groups=d['signer_groups'], signer_decisions=latest(SDEC, 'group'), page=page_version())


def decide(body):
    if body.get('page') != page_version():
        return 409, 'This page is from an older version of the tool. Reload (Ctrl+Shift+R) and do this item again.'
    d, by = items()
    if body.get('built') != d['built']:
        return 409, 'The review items were rebuilt while this page was open. Reload the page and do this item again.'
    who = str(body.get('reviewer', '')).strip()[:40]
    if not who:
        return 400, 'type your name in Reviewer first'
    it = by.get(body.get('slot'))
    if not it:
        return 400, 'no such item'
    L = ledger()
    try:
        rc.check_source(it['rid'], L)
    except SystemExit as e:
        return 409, str(e)
    if body.get('sig') != it['sig']:
        return 409, 'the original changed after the items were built; rebuild the items'
    ch = str(body.get('choice', ''))
    gb = {g[0] for g in d['glossbook'].get(it['cat'], [])}
    if ch not in CHOICES and ch not in gb:
        return 400, f'choose a gloss of category {it["cat"]} or one of: {", ".join(sorted(CHOICES))}'
    if ch == 'wrong_sign' and it.get('retake') != 'first take':
        return 400, 'this slot is not a first take of a retake, so it cannot be marked as a wrong sign replaced by a retake'
    s = e = ''
    if ch in gb:
        try:
            s, e = int(body['start_f']), int(body['end_f'])
        except Exception:
            return 400, 'set the cut (in and out points)'
        if not (it['a0'] <= s <= e < it['b0']):
            return 400, f'the cut {s}-{e} is outside the window shown ({it["a0"]}-{it["b0"] - 1})'
        if e - s + 1 < MIN_LEN:
            return 400, f'the cut is shorter than {MIN_LEN} frames'
        if not body.get('viewed'):
            return 400, 'watch the cut first (70% of its frames)'
    if not body.get('heard') and L[it['rid']]['has_audio'] == '1':
        return 400, 'listen to the announcement first (play from the start of the window)'
    row = dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), reviewer=who, slot=it['id'], rid=it['rid'], cat=it['cat'],
               choice=ch, start_f=s, end_f=e, note=str(body.get('note', ''))[:300], built=d['built'], sig=it['sig'],
               page=body['page'])
    with lock:
        new = not os.path.exists(DEC)
        with open(DEC, 'a', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
    return 200, 'ok'


def signer(body):
    if body.get('page') != page_version():
        return 409, 'This page is from an older version of the tool. Reload the page.'
    who = str(body.get('reviewer', '')).strip()[:40]
    if not who:
        return 400, 'type your name in Reviewer first'
    d, _ = items()
    g = str(body.get('group', ''))
    groups = {x['group']: x for x in d['signer_groups']}
    if g not in groups and not any(g in x['files'] for x in d['signer_groups']):
        return 400, 'unknown group or file'
    s = str(body.get('signer', '')).strip()
    if not (re.fullmatch(r'\d\d', s) or s == 'none'):
        return 400, "signer must be two digits (e.g. 07) or 'none'"
    if not body.get('looked'):
        return 400, 'look at the thumbnails first'
    with lock:
        new = not os.path.exists(SDEC)
        os.makedirs(os.path.dirname(SDEC), exist_ok=True)
        with open(SDEC, 'a', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=SFIELDS)
            if new:
                w.writeheader()
            w.writerow(dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), reviewer=who, group=g, signer=s,
                            note=str(body.get('note', ''))[:300]))
    return 200, 'ok'


def thumb(rid, frac):
    """a JPEG of one frame of an original (for the Signers view)."""
    L = ledger()
    if rid not in L:
        return None
    rc.check_source(rid, L)
    key = hashlib.sha1(f'{rid}|{frac}|{L[rid]["size"]}'.encode()).hexdigest()[:20]
    dst = f'{CACHE}/{key}.jpg'
    if not os.path.exists(dst):
        t = float(L[rid]['duration'] or 0) * frac
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', f'{t:.2f}', '-i', rc.path_of(rid), '-frames:v', '1',
                        '-vf', 'scale=-2:240', dst + '.tmp.jpg'], capture_output=True)
        if not os.path.exists(dst + '.tmp.jpg'):
            return None
        os.replace(dst + '.tmp.jpg', dst)
    return dst
