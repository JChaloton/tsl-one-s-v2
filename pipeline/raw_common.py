"""Shared rules and guards for working from the original recordings (see RAW_PIPELINE_SAFETY.md).

Every original is identified by its path relative to the raw root ('rid'), e.g.
  '13.01.2025_Sot_Chon_720p/25_Sports/IMG_0084_720p.mp4'
never by its file name alone: 328 file names repeat inside one school (camera counters restart), so a name-keyed
store would silently give one file's pose or transcript to another.

Guards (each raises SystemExit, so a run stops instead of continuing on bad input):
  guard_readonly()   the raw root must be on a read-only mount
  guard_space()      C: must have >= MIN_FREE_GB free (the Google Drive cache lives there)
  check_source(rid)  the original must still have the size and mtime recorded in the ledger
"""
import csv, hashlib, os, re, shutil, sys

H = os.path.expanduser('~/tsl-one-s-v2')
RAW = os.environ.get('RAW_ROOT', '/mnt/g/My Drive/Datasets/TSL-ONE Raw videos (1)')
W = os.environ.get('RAW_WORK', f'{H}/work/raw')     # all outputs of the raw pipeline (RAW_WORK: alarm test only)
LEDGER = f'{W}/ledger.csv'
POSE = os.environ.get('RAW_POSE', f'{H}/pose_orig')  # pose of originals, keyed by rid: pose_orig/<rid>.npz
EXCLUDED = f'{W}/excluded_folders.csv'    # folders not processed, with the reason (author decisions)
VIDEO_EXT = ('.mp4', '.mov', '.mts', '.avi', '.m4v')
MIN_FREE_GB = 30
HASH_BYTES = 256 * 1024


def rid_of(path):
    p = os.path.abspath(path)
    root = os.path.abspath(RAW)
    if not p.startswith(root + os.sep):
        raise SystemExit(f'not under the raw root: {path}')
    return p[len(root) + 1:]


E_ROOT = os.environ.get('RAW_E', '/mnt/e')   # the author's camera originals (see raw_source.py)
_led = {}


def g_path(rid):
    """the 720p copy on G: (the rid is always its path there)."""
    return os.path.join(RAW, rid)


def path_of(rid, ledger=None):
    """the file actually used for rid: the E: camera original when the ledger says so (verified by raw_source.py),
    else the G: copy. Frame numbers, times and checks always refer to this file."""
    if ledger is None:
        if os.path.exists(LEDGER):
            m = os.path.getmtime(LEDGER)
            if _led.get('m') != m:
                _led.update(m=m, L={r['rid']: r for r in csv.DictReader(open(LEDGER, encoding='utf-8'))})
            ledger = _led['L']
        else:
            ledger = {}
    r = ledger.get(rid)
    if r and r.get('src') == 'E':
        p = r['src_path']
        if not os.path.abspath(p).startswith(os.path.abspath(E_ROOT) + os.sep):
            raise SystemExit(f'STOP: ledger source of {rid} is outside E: ({p})')
        return p
    return g_path(rid)


def parts(rid):
    """-> (school, category folder or '', file). Files at the school root or in a folder without a category
    number get category folder ''."""
    p = rid.split('/')
    school, f = p[0], p[-1]
    folder = p[1] if len(p) == 3 else ''
    if folder and not re.match(r'^\d+_', folder):
        folder = ''
    return school, folder, f


def cat_id(folder):
    """'25_Sports' -> '25', '8_RelativeFamilyFriends' -> '08', '' -> ''."""
    m = re.match(r'^(\d+)_', folder or '')
    return m.group(1).zfill(2) if m else ''


def pose_path(rid):
    return os.path.join(POSE, rid + '.npz')


def _mount_opts(path):
    root = os.path.abspath(path)
    best = None
    for line in open('/proc/mounts'):
        dev, mnt, fs, opts = line.split()[:4]
        mnt = mnt.replace('\\040', ' ')
        if root == mnt or root.startswith(mnt.rstrip('/') + '/'):
            if best is None or len(mnt) > len(best[0]):
                best = (mnt, opts.split(','))
    return best


def guard_readonly(root=None):
    """G: (and E: whenever it is mounted) must be on read-only mounts: the originals can then not be changed."""
    if os.environ.get('RAW_ALLOW_RW') == 'selftest':      # only the alarm test, on its own copies
        return
    roots = [root] if root else [RAW] + ([E_ROOT] if os.path.ismount(E_ROOT) else [])
    for r in roots:
        best = _mount_opts(r)
        if best is None or best[0] == '/' or 'ro' not in best[1]:
            raise SystemExit(f'STOP: {r} is not on a read-only mount. Mount it with e.g.: '
                             f'sudo mount -t drvfs {"E:" if r == E_ROOT else "G:"} {"/mnt/e" if r == E_ROOT else "/mnt/g"} -o ro')


def guard_space(path='/mnt/c', min_gb=MIN_FREE_GB):
    if not os.path.exists(path):
        return
    free = shutil.disk_usage(path).free / 1e9
    if free < min_gb:
        raise SystemExit(f'STOP: only {free:.0f} GB free on {path} (minimum {min_gb} GB; the Drive cache lives there)')


def quick_hash(path, size=None):
    """sha256 of size + first and last HASH_BYTES. Same recording in two places -> same hash."""
    size = os.path.getsize(path) if size is None else size
    h = hashlib.sha256(str(size).encode())
    with open(path, 'rb') as f:
        h.update(f.read(HASH_BYTES))
        if size > 2 * HASH_BYTES:
            f.seek(size - HASH_BYTES)
            h.update(f.read(HASH_BYTES))
    return h.hexdigest()[:24]


def load_ledger():
    if not os.path.exists(LEDGER):
        raise SystemExit(f'STOP: no ledger ({LEDGER}); run raw_probe.py first')
    L = {r['rid']: r for r in csv.DictReader(open(LEDGER, encoding='utf-8'))}
    keys = [os.path.normcase(k) for k in L]
    if len(set(keys)) != len(keys):
        raise SystemExit('STOP: two ledger rows resolve to the same key')
    return L


def excluded():
    if not os.path.exists(EXCLUDED):
        return {}
    return {r['folder']: r for r in csv.DictReader(open(EXCLUDED, encoding='utf-8'))}


def check_source(rid, ledger):
    """the original must be unchanged since it was probed (size and mtime)."""
    r = ledger.get(rid)
    if r is None:
        raise SystemExit(f'STOP: {rid} is not in the ledger')
    st = os.stat(path_of(rid, ledger))
    if str(st.st_size) != r['size'] or str(int(st.st_mtime)) != r['mtime']:
        raise SystemExit(f'STOP: {rid} changed since it was probed (size/mtime); re-run raw_probe.py for it')


def write_csv(path, rows, fields=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not rows and not fields:
        open(path + '.tmp', 'w').close()
    else:
        with open(path + '.tmp', 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=fields or list(rows[0]), extrasaction='raise')
            w.writeheader(); w.writerows(rows)
    os.replace(path + '.tmp', path)


def log(*a):
    print(*a, flush=True, file=sys.stdout)
