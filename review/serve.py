"""Local review tool for the V2 label review queue. Runs on this computer only (127.0.0.1); nothing is uploaded.

usage: python review/serve.py [--port 8765]
then open http://localhost:8765 in a browser on this PC.

- Videos: the Desktop-copy clips are read (never changed); a small 360p H.264 preview is made on first view and
  cached in review/cache/ (browsers cannot play the MPEG-4 Part 2 originals). A preview is used only if it has the
  same number of frames as the source and starts at time 0, so a frame shown in the page is the same frame in the
  source.
- Decisions are appended to review/decisions.csv (time, reviewer, clip, cat, choice, note, via); the latest row
  per clip counts. Splits of long clips (Trim panel) are appended to review/splits.csv; the latest row per clip
  counts and decisions.csv gets a row with choice 'split'. Nothing else is written.

Safeguards:
- The page is never cached, and every save carries the page's version: a page left open from an older version of
  the tool is refused and asked to reload.
- items.json and work/split_proposals.json are re-read when they change on disk.
- 'retaken' (wrong sign, replaced by its retake) is accepted only for a clip that is the first take of a retake group.
- Exit button: runs pipeline/after_review.py (your decisions into the labels + check_decisions.py) as a separate
  process, so closing the page or this server does not stop it; while it runs, saves are refused (the check reads
  decisions.csv, a decision saved half-way would make it fail). At start, a run that was cut off is undone
  (after_review.py --recover). /api/shutdown stops this server (to free memory) after the page asks.
- A split is checked again here (the page checks too): inside the clip, no overlaps, minimum length, every piece
  labelled with a gloss of the clip's category (or junk), no gloss twice, each piece viewed, the proposal not
  blocked, and the source video unchanged since the proposal was made.
"""
import argparse, csv, hashlib, json, os, re, subprocess, threading, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import unquote, urlparse, parse_qs
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pipeline'))
import job_watch                                 # which cutting-from-originals jobs run, and are they stuck
import jobs_status                               # the Jobs page: everything running, progress, restarts
import raw_api                                   # the Originals page (cuts from the original recordings)

H = os.path.expanduser('~/tsl-one-s-v2')
R = f'{H}/review'
LINK = f'{H}/work/linkdir_all'
CACHE = f'{R}/cache'
OUTD = os.environ.get('REVIEW_OUT_DIR', R)      # for testing only: write decisions somewhere else
DEC = f'{OUTD}/decisions.csv'
SPL = f'{OUTD}/splits.csv'
PROP = f'{H}/work/split_proposals.json'
FIELDS = ['time', 'reviewer', 'clip', 'cat', 'choice', 'note', 'via']
SFIELDS = ['time', 'reviewer', 'clip', 'cat', 'n_frames', 'sig', 'proposal_created', 'n_pieces', 'pieces', 'note']
NAME = re.compile(r'^[0-9A-Za-z_ ()\-]+$')
MIN_PIECE = 6
lock = threading.Lock()
AR = os.environ.get('REVIEW_AR_SCRIPT', f'{H}/pipeline/after_review.py')       # env: for testing only
ARW = os.environ.get('REVIEW_AR_WORK', f'{H}/work')
AR_STATUS = f'{ARW}/after_review.status.json'
AR_STAMP = f'{ARW}/after_review.last_ok'
PYX = os.path.expanduser('~/miniconda3/envs/video_trim_gpu/bin/python')
SERVER = None
os.makedirs(CACHE, exist_ok=True)
KNOWN = set(os.listdir(LINK))
_cache = {}


def cached_json(path):
    """re-read a JSON file whenever it changes on disk."""
    m = os.path.getmtime(path) if os.path.exists(path) else 0
    if path not in _cache or _cache[path][0] != m:
        _cache[path] = (m, json.load(open(path)) if m else {})
    return _cache[path][1]


def items():
    return cached_json(f'{R}/items.json')


def proposals():
    return cached_json(PROP).get('clips', {})


def app_version():
    return hashlib.sha1(open(f'{R}/index.html', 'rb').read()).hexdigest()[:10]


def ar_status():
    """the after-review run: its status file, plus whether it is active and how many decisions are new."""
    try:
        st = json.load(open(AR_STATUS))
    except (OSError, ValueError):
        st = {}
    pid = st.get('pid')
    st['active'] = st.get('state') in ('waiting', 'running') and bool(pid) and os.path.exists(f'/proc/{pid}')
    last = os.path.getmtime(AR_STAMP) if os.path.exists(AR_STAMP) else 0
    st['last_ok_time'] = time.strftime('%Y-%m-%d %H:%M', time.localtime(last)) if last else ''
    since = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(last)) if last else ''
    n = 0
    if os.path.exists(DEC):
        n = len({r['clip'] for r in csv.DictReader(open(DEC)) if r['time'] > since})   # clips, not save rows
    st['n_new'] = n
    if not (st['active'] and st.get('state') == 'waiting' and st.get('raw_info')):
        st['raw_info'] = job_watch.jobs()                       # the waiting run refreshes its own every 30 s
    st['raw_busy'] = bool(st['raw_info'])
    st['now'] = time.time()
    try:
        T = json.load(open(f'{ARW}/after_review.timings.json'))
    except (OSError, ValueError):
        T = {}
    st['expected_total'] = sum(T.get(k, v) for k, v in dict(align=300, finalize=15, queue=3, extras=60, page=25, check=75).items())
    return st


def ar_start(quick=False):
    st = ar_status()
    if st['active']:
        return st
    subprocess.Popen([PYX, AR] + (['--quick'] if quick else []), cwd=f'{H}/pipeline', stdout=subprocess.DEVNULL,
                     stderr=open(f'{ARW}/after_review.stderr.log', 'a'), start_new_session=True)
    for _ in range(40):                                         # wait until the run has written its status
        time.sleep(0.25)
        st = ar_status()
        if st['active']:
            break
    return st


def latest(path):
    out = {}
    if os.path.exists(path):
        for r in csv.DictReader(open(path)):
            out[r['clip']] = r
    return out


def source_sig(clip):
    st = os.stat(os.path.realpath(f'{LINK}/{clip}.mp4'))
    return f'{st.st_size}:{int(st.st_mtime)}'


def probe(path, count=False):
    args = ['ffprobe', '-v', 'error', '-select_streams', 'v']
    args += ['-count_frames', '-show_entries', 'stream=nb_read_frames,start_time'] if count else ['-show_entries', 'stream=nb_frames,start_time']
    r = subprocess.run(args + ['-of', 'json', path], capture_output=True, text=True, timeout=120)
    s = json.loads(r.stdout or '{}').get('streams', [{}])[0]
    n = s.get('nb_read_frames') if count else s.get('nb_frames')
    return int(n) if n not in (None, 'N/A') else -1, float(s.get('start_time') or 0)


def preview(clip):
    if not NAME.match(clip) or clip + '.mp4' not in KNOWN:
        return None
    dst = os.path.join(CACHE, clip + '.mp4')
    if not os.path.exists(dst):
        tmp = dst + '.part.mp4'
        src = os.path.join(LINK, clip + '.mp4')
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', src, '-vf', 'scale=-2:360', '-vsync', 'passthrough',
                        '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '26', '-g', '15', '-an', '-movflags', '+faststart', tmp],
                       check=False)
        if not os.path.exists(tmp):
            return None
        os.replace(tmp, dst)
    return dst


def check_preview(clip, f):
    """the preview must have the source's frame count and start at 0 (else frame numbers in the page are wrong)."""
    ok = f + '.ok'
    if os.path.exists(ok) and os.path.getmtime(ok) >= os.path.getmtime(f):
        return None
    ns, _ = probe(os.path.join(LINK, clip + '.mp4'))
    if ns < 0:
        ns, _ = probe(os.path.join(LINK, clip + '.mp4'), count=True)
    npv, st = probe(f, count=True)
    if ns != npv or abs(st) > 0.001:
        os.remove(f)
        return f'preview check failed for {clip}: source {ns} frames, preview {npv} frames, start {st:.3f}s'
    open(ok, 'w').close()
    return None


def check_split(d):
    """-> (error or None, cleaned pieces)"""
    clip = d.get('clip', '')
    P = proposals().get(clip)
    if not P:
        return 'no split proposal for this clip', None
    if P.get('blocked'):
        return 'this clip is blocked (video and pose frame counts differ); mark it M instead', None
    if source_sig(clip) != P['sig']:
        return 'the source video changed after the proposal was made; re-run pipeline/split_long.py', None
    if d.get('proposal_created') != cached_json(PROP).get('created'):
        return 'the proposals were rebuilt while this page was open; reload the page', None
    n = int(P['n_frames'])
    gb = {g for g, _ in items().get('glossbook', {}).get(P['cat'], [])}
    pcs = d.get('pieces') or []
    if not 1 <= len(pcs) <= 80:
        return 'no pieces', None
    out, prev_end, seen_g = [], -1, {}
    for k, p in enumerate(pcs, 1):
        try:
            s, e = int(p['start']), int(p['end'])
        except Exception:
            return f'piece {k}: bad frame numbers', None
        g = str(p.get('gid', ''))
        if not (0 <= s <= e < n):
            return f'piece {k}: frames {s}-{e} are outside the clip (0-{n - 1})', None
        if s <= prev_end:
            return f'piece {k} overlaps the piece before it', None
        if e - s + 1 < MIN_PIECE:
            return f'piece {k} is shorter than {MIN_PIECE} frames', None
        if g != 'junk' and g not in gb:
            return f'piece {k}: no gloss chosen (or the gloss is not in category {P["cat"]})', None
        if g != 'junk' and g in seen_g:
            return f'pieces {seen_g[g]} and {k} have the same gloss {g}: if one is a retake, label it junk and say so in the note', None
        if not p.get('viewed'):
            return f'piece {k} has not been watched yet', None
        if g != 'junk':
            seen_g[g] = k
        prev_end = e
        out.append(dict(start=s, end=e, gid=g, how=str(p.get('how', ''))[:20], flags=len(p.get('flags') or [])))
    if not seen_g:
        return 'every piece is junk: use J (not a sign) or M instead', None
    return None, out


class Hd(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype='application/json', cache=False, extra=None):
        if isinstance(body, str):
            body = body.encode()
        self.send_response(code); self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'max-age=86400' if cache else 'no-store')
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers(); self.wfile.write(body)

    def err(self, code, msg):
        return self.send(code, json.dumps({'error': msg}, ensure_ascii=False))

    def send_video(self, f):
        data = open(f, 'rb').read(); size = len(data)
        rng = self.headers.get('Range')
        m = re.match(r'bytes=(\d*)-(\d*)', rng or '')
        if not m:
            return self.send(200, data, 'video/mp4', cache=True, extra={'Accept-Ranges': 'bytes'})
        a = int(m.group(1)) if m.group(1) else max(0, size - int(m.group(2) or 0))
        b = int(m.group(2)) if m.group(1) and m.group(2) else size - 1
        b = min(b, size - 1)
        if a > b:
            return self.send(416, b'', 'video/mp4', extra={'Content-Range': f'bytes */{size}'})
        self.send_response(206); self.send_header('Content-Type', 'video/mp4')
        self.send_header('Accept-Ranges', 'bytes'); self.send_header('Content-Range', f'bytes {a}-{b}/{size}')
        self.send_header('Content-Length', str(b - a + 1)); self.send_header('Cache-Control', 'max-age=86400')
        self.end_headers(); self.wfile.write(data[a:b + 1])

    def do_GET(self):
        u = urlparse(self.path); p = u.path
        if p in ('/', '/index.html'):
            html = open(f'{R}/index.html', encoding='utf-8').read().replace('__APP_VERSION__', app_version())
            return self.send(200, html, 'text/html; charset=utf-8')
        if p == '/api/items':
            P = proposals()
            return self.send(200, json.dumps(dict(items(), decisions=latest(DEC), splits=latest(SPL), app_version=app_version(),
                                                  proposal_created=cached_json(PROP).get('created'),
                                                  has_split=sorted(P)), ensure_ascii=False))
        if p == '/api/proposal':
            c = parse_qs(u.query).get('clip', [''])[0]
            P = proposals().get(c)
            if not P:
                return self.err(404, 'no proposal')
            return self.send(200, json.dumps(dict(P, proposal_created=cached_json(PROP).get('created')), ensure_ascii=False))
        if p == '/originals':
            html = open(f'{R}/originals.html', encoding='utf-8').read().replace('__PAGE_VERSION__', raw_api.page_version())
            return self.send(200, html, 'text/html; charset=utf-8')
        if p == '/api/raw/items':
            return self.send(200, json.dumps(raw_api.api_items(), ensure_ascii=False))
        if p == '/raw/preview.mp4':
            f, e = raw_api.preview(parse_qs(u.query).get('slot', [''])[0])
            return self.send_video(f) if f else self.send(409, e, 'text/plain')
        if p == '/raw/thumb.jpg':
            q = parse_qs(u.query)
            try:
                f = raw_api.thumb(q.get('rid', [''])[0], float(q.get('at', ['0.5'])[0]))
            except SystemExit as e:
                return self.send(409, str(e), 'text/plain')
            return self.send(200, open(f, 'rb').read(), 'image/jpeg', cache=True) if f else self.send(404, 'no frame', 'text/plain')
        if p == '/api/after_review':
            return self.send(200, json.dumps(ar_status(), ensure_ascii=False))
        if p == '/jobs':                                   # what runs on this computer (read-only, see jobs_status.py)
            return self.send(200, open(os.path.expanduser('~/tools/jobwatch/page.html'), encoding='utf-8').read(),
                             'text/html; charset=utf-8')
        if p == '/api/jobs':
            return self.send(200, json.dumps(jobs_status.collect(), ensure_ascii=False))
        if p == '/api/selftest':
            f = f'{H}/work/split_selftest.json'
            return self.send(200, open(f).read() if os.path.exists(f) else '{}')
        if p.startswith('/video/') and p.endswith('.mp4'):
            clip = unquote(p[7:-4])
            f = preview(clip)
            if not f:
                return self.send(404, 'no video', 'text/plain')
            if parse_qs(u.query).get('check'):
                e = check_preview(clip, f)
                if e:
                    return self.send(409, e, 'text/plain')
                f = preview(clip)
            return self.send_video(f)
        self.send(404, 'not found', 'text/plain')

    def body(self):
        n = int(self.headers.get('Content-Length', 0))
        return json.loads(self.rfile.read(n))

    def do_POST(self):
        if self.path == '/api/after_review/start':
            d = self.body()
            return self.send(200, json.dumps(ar_start(bool(d.get('quick'))), ensure_ascii=False))
        if self.path == '/api/shutdown':
            self.send(200, '{"ok":true}')
            print('shut down from the page', flush=True)
            threading.Thread(target=SERVER.shutdown, daemon=True).start()
            return
        if self.path in ('/api/decide', '/api/split') and ar_status()['active']:
            return self.err(409, 'Your decisions are being put into the labels and checked right now; saving is '
                                 'paused until that has finished (see the Exit panel).')
        if self.path in ('/api/raw/decide', '/api/raw/signer'):
            code, msg = (raw_api.decide if self.path.endswith('decide') else raw_api.signer)(self.body())
            return self.send(code, json.dumps({'ok': True} if code == 200 else {'error': msg}, ensure_ascii=False))
        if self.path not in ('/api/decide', '/api/split'):
            return self.send(404, 'not found', 'text/plain')
        d = self.body()
        if d.get('app_version') != app_version():
            return self.err(409, 'This page is from an older version of the review tool. Reload the page (Ctrl+Shift+R) and do this item again.')
        who = str(d.get('reviewer', '')).strip()[:40]
        if not who:
            return self.err(400, 'type your name in Reviewer first')
        t = time.strftime('%Y-%m-%d %H:%M:%S')
        if self.path == '/api/split':
            e, pcs = check_split(d)
            if e:
                return self.err(400, e)
            c = d['clip']; P = proposals()[c]
            with lock:
                for path, fields, rows in (
                        (SPL, SFIELDS, [dict(time=t, reviewer=who, clip=c, cat=P['cat'], n_frames=P['n_frames'], sig=P['sig'],
                                             proposal_created=d['proposal_created'], n_pieces=len(pcs),
                                             pieces=json.dumps(pcs), note=str(d.get('note', ''))[:300])]),
                        (DEC, FIELDS, [dict(time=t, reviewer=who, clip=c, cat=P['cat'], choice='split',
                                            note=str(d.get('note', ''))[:300], via='trim')])):
                    new = not os.path.exists(path)
                    with open(path, 'a', newline='') as fh:
                        w = csv.DictWriter(fh, fieldnames=fields)
                        if new:
                            w.writeheader()
                        w.writerows(rows)
            return self.send(200, json.dumps({'ok': True, 'pieces': len(pcs)}))
        clips = d.get('clips') or []
        if not clips or not all(isinstance(c, str) and NAME.match(c) for c in clips):
            return self.err(400, 'bad clips')
        choices = d.get('choices') or [d.get('choice', '')] * len(clips)
        if len(choices) != len(clips):
            return self.err(400, 'clips and choices differ in length')
        firsts = {it['retake']['first'] for it in items()['items'] if it.get('retake') and it['retake'].get('first')}
        bad = [c for c, ch in zip(clips, choices) if ch == 'retaken' and c not in firsts]
        if bad:
            return self.err(400, f'{", ".join(bad)} has no retake, so it cannot be marked as replaced by one')
        with lock:
            new = not os.path.exists(DEC)
            with open(DEC, 'a', newline='') as fh:
                w = csv.DictWriter(fh, fieldnames=FIELDS)
                if new:
                    w.writeheader()
                for c, ch in zip(clips, choices):
                    w.writerow(dict(time=t, reviewer=who, clip=c, cat=str(d.get('cat', ''))[:4],
                                    choice=str(ch)[:40], note=str(d.get('note', ''))[:300], via=str(d.get('via', 'single'))[:20]))
        self.send(200, '{"ok":true}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--port', type=int, default=8765)
    a = ap.parse_args()
    print(f'Review tool: http://localhost:{a.port}  ({len(items()["items"])} items; {len(proposals())} split proposals; '
          f'decisions -> {DEC})', flush=True)
    r = subprocess.run([PYX, AR, '--recover'], capture_output=True, text=True)
    print('after-review:', (r.stdout or r.stderr).strip(), flush=True)
    SERVER = ThreadingHTTPServer(('127.0.0.1', a.port), Hd)
    SERVER.serve_forever()
    SERVER.server_close()                                       # free the port at once (Exit -> Close the review tool)
