"""Which cutting-from-originals jobs (pipeline/raw_*.py) are running, and are they still doing anything?

Used by after_review.py (it waits for these jobs before it rewrites the label table) and by review/serve.py (the
Exit dialog shows what it waits on). A job that hangs never ends, so the waiting would never end either; this
module tells the reviewer which job it is, when it last did something, and whether it looks stuck.

A job is a python process running a raw_*.py script whose parent is not itself a raw job (raw_school.py's steps
and pool workers belong to the job that started them). Its activity is the CPU time of its whole process tree
plus the time its log (work/raw/logs/<school>.log) was last written:
  busy     the tree used >= BUSY_CPU s of CPU since the last look (the first look measures over SAMPLE_S)
  idle_s   seconds since it was last busy or last wrote its log
  stalled  idle_s > STALL_S: no CPU and no log line for that long; it will most likely never finish by itself
"""
import os, re, threading, time

H = os.path.expanduser('~/tsl-one-s-v2')
LOGDIR = os.environ.get('RAW_LOGDIR', f'{H}/work/raw/logs')
STALL_S = int(os.environ.get('RAW_STALL_S', 20 * 60))   # env: alarm test only
BUSY_CPU = 0.2
SAMPLE_S = 2.0
HZ = os.sysconf('SC_CLK_TCK')
NOISE = re.compile(r'^[WIEF]\d{4} |^WARNING: All log messages|^INFO: ')   # MediaPipe / TF log lines
SCRIPT = re.compile(r'(^|/)raw_\w+\.py$')
_seen = {}                       # (pid, start) -> dict(cpu, t, last_active)
_lock = threading.Lock()         # serve.py asks from several request threads


def _btime():
    for line in open('/proc/stat'):
        if line.startswith('btime'):
            return int(line.split()[1])
    return 0


def _procs():
    out = {}
    for d in os.listdir('/proc'):
        if not d.isdigit():
            continue
        try:
            cmd = [c.decode(errors='replace') for c in open(f'/proc/{d}/cmdline', 'rb').read().split(b'\0') if c]
            stat = open(f'/proc/{d}/stat').read()
        except OSError:
            continue
        f = stat[stat.rfind(')') + 2:].split()     # fields from 3 (state) on; the name may contain spaces
        out[int(d)] = dict(cmd=cmd, ppid=int(f[1]), cpu=(int(f[11]) + int(f[12])) / HZ, start=int(f[19]))
    return out


def _script(cmd):
    """the raw_*.py script when cmd is python running one, else None (shells, pgrep, editors are not jobs)."""
    if not cmd or not os.path.basename(cmd[0]).startswith('python'):
        return None
    for c in cmd[1:3]:
        if SCRIPT.search(c):
            return c
    return None


def _arg(cmd, script):
    """-> (school, cats) from '--school X' or the first positional argument, and '--cats'."""
    a = cmd[cmd.index(script) + 1:]
    school = a[a.index('--school') + 1] if '--school' in a[:-1] else next((x for x in a if not x.startswith('-')), '')
    cats = a[a.index('--cats') + 1] if '--cats' in a[:-1] else ''
    return school, cats


def _tail(path):
    try:
        with open(path, 'rb') as fh:
            fh.seek(max(0, os.path.getsize(path) - 4096))
            lines = [l for l in fh.read().decode(errors='replace').splitlines()
                     if l.strip() and not NOISE.match(l)]
        return lines[-1].strip()[:200] if lines else ''
    except OSError:
        return ''


def _snapshot():
    P = _procs()
    jobs = [p for p, v in P.items() if _script(v['cmd']) and not _script(P.get(v['ppid'], {}).get('cmd'))]
    kids = {}
    for p, v in P.items():
        kids.setdefault(v['ppid'], []).append(p)

    def tree_cpu(p):
        tot, stack = 0.0, [p]
        while stack:
            q = stack.pop()
            tot += P[q]['cpu'] if q in P else 0.0
            stack.extend(kids.get(q, []))
        return tot, len(stack)
    return P, jobs, tree_cpu


def jobs():
    """-> list of dicts, one per running raw job, oldest first (see the module doc for busy / idle_s / stalled)."""
    with _lock:
        return _jobs()


def _jobs():
    P, top, tree_cpu = _snapshot()
    if any((p, P[p]['start']) not in _seen for p in top):        # a job seen for the first time: measure its CPU
        before = {p: tree_cpu(p)[0] for p in top}
        time.sleep(SAMPLE_S)
        P, top, tree_cpu = _snapshot()
        for p in top:
            k = (p, P[p]['start'])
            if k not in _seen and p in before:
                _seen[k] = dict(cpu=before[p], t=time.time() - SAMPLE_S, last_active=None)
    now, bt, out = time.time(), _btime(), []
    for p in sorted(top, key=lambda q: P[q]['start']):
        v = P[p]; script = _script(v['cmd'])
        school, cats = _arg(v['cmd'], script)
        k = (p, v['start'])
        started = bt + v['start'] / HZ
        cpu = tree_cpu(p)[0]
        logf = f'{LOGDIR}/{school}.log' if school else ''
        log_t = os.path.getmtime(logf) if logf and os.path.exists(logf) else 0
        s = _seen.setdefault(k, dict(cpu=cpu, t=now, last_active=None))
        busy = cpu - s['cpu'] >= BUSY_CPU
        la = max(x for x in (s['last_active'] or 0, log_t if log_t >= started - 1 else 0, started) if x)
        if busy:
            la = now
        s.update(cpu=cpu, t=now, last_active=la)
        idle = max(0.0, now - la)
        out.append(dict(pid=p, script=os.path.basename(script), school=school, cats=cats, started=started,
                        cpu_s=round(cpu, 1), busy=busy, last_active=la, idle_s=round(idle),
                        stalled=idle > STALL_S, log=os.path.relpath(logf, H) if log_t else '',
                        log_time=log_t, log_last=_tail(logf) if log_t else '',
                        cmd=' '.join(v['cmd'])[:200]))
    live = {(p, P[p]['start']) for p in top}
    for k in list(_seen):
        if k not in live:
            del _seen[k]
    return out


if __name__ == '__main__':
    import json
    for j in jobs():
        print(json.dumps(j, ensure_ascii=False, indent=1))
