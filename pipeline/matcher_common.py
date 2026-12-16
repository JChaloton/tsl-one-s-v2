"""Shared parts of the learned pose matcher (matcher_features.py, matcher_train.py).

Safety for running beside other jobs on this laptop (7 GB RAM):
  be_polite()   lowest CPU priority, and tells Linux to kill THIS process first if memory runs out
                (oom_score_adj 1000), so a running cutting job (raw_*.py) is never the one killed
  mem_ok()      MemAvailable above a floor; scripts refuse to start below it and stop cleanly if it drops
"""
import csv, os

H = os.path.expanduser('~/tsl-one-s-v2')
OUT = f'{H}/work/matcher'
FEATS = f'{OUT}/feats.npz'
MIN_FREE_MB = int(os.environ.get('MATCHER_MIN_FREE_MB', 700))
# labels that are confirmed independently of any pose matcher being trained here ('spoken' is excluded: the matcher
# checks the spoken word in the originals pipeline, so it must not learn from it)
TRAIN_OK = ('keep', 'v1_link', 'auto', 'reviewed')
# test answers: confirmed by a person or by the published V1 (with label updates applied), never by a matcher
GOLD = ('v1_link', 'reviewed')


def be_polite():
    try:
        os.nice(19)
    except OSError:
        pass
    try:
        open('/proc/self/oom_score_adj', 'w').write('1000')
    except OSError:
        pass


def mem_free_mb():
    for line in open('/proc/meminfo'):
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) // 1024
    return 0


def mem_ok(floor=None):
    return mem_free_mb() >= (floor or MIN_FREE_MB)


def labels():
    """{clip: (signer, cat, final_gid, decision)} from both label tables (current pipeline output)."""
    out = {}
    for p in ('work/v2_labels.csv', 'work/v2_extra_labels.csv'):
        for r in csv.DictReader(open(f'{H}/{p}', encoding='utf-8')):
            out[r['clip']] = (r['signer'], r['cat'], r.get('final_gid', ''), r['decision'])
    return out
