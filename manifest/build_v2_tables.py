"""Put the V2 working tables into the manifest (tsl_one_s_manifest.sqlite), so one file holds the whole dataset.

usage: build_v2_tables.py            (any Python 3; reads only, then replaces the manifest in one step)

Reads (never changes):
  work/gloss_thai.csv        the ~2,000-gloss prompt list           -> v2_glosses
  work/raw/ledger.csv        every original recording               -> v2_raw_files
  work/v2_clips.csv          every processed (Desktop) clip         -> v2_clips
  work/v2_labels.csv, work/v2_extra_labels.csv   their V2 labels    -> v2_clips (status 'dup' -> v2_clip_duplicates)
Writes: the v2_* tables (schema_v2.sql) in manifest/tsl_one_s_manifest.sqlite. The V1 tables are not touched.
The new manifest is built in a copy and swapped in only when complete, so a failure leaves the old one as it was.
Run automatically after every passing review update (pipeline/after_review.py); check with check_v2_manifest.py.
"""
import csv, hashlib, os, shutil, sqlite3, subprocess, sys, time

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB = f'{H}/manifest/tsl_one_s_manifest.sqlite'
INPUTS = ['work/gloss_thai.csv', 'work/raw/ledger.csv', 'work/v2_clips.csv', 'work/v2_labels.csv',
          'work/v2_extra_labels.csv']
LABELLED = {'keep', 'auto', 'v1_link', 'reviewed', 'spoken'}        # reviewed without a gloss = rejected by the reviewer
NO_LABEL = {'retaken', 'v1_retaken', 'v1_reject'}           # a first take that was retaken, or a rejected V1 clip


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def rows(p):
    with open(f'{H}/{p}', newline='', encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def num(x, f=float):
    try:
        return f(x) if x not in ('', None) else None
    except ValueError:
        return None


def label_state(decision, gid):
    if decision == 'review':
        return 'pending_review'
    if decision in LABELLED and gid:
        return 'labelled'
    return 'no_label'


def build():
    for p in INPUTS:
        if not os.path.exists(f'{H}/{p}'):
            sys.exit(f'missing input {p}; nothing changed')
    hashes = {p: sha256(f'{H}/{p}') for p in INPUTS}           # hashed before reading: a change during the run shows
    tmp = DB + '.v2build.tmp'
    shutil.copy2(DB, tmp)
    con = sqlite3.connect(tmp)
    try:
        con.executescript(open(f'{H}/manifest/schema_v2.sql', encoding='utf-8').read())
        v1 = dict(con.execute('SELECT gloss_id, english FROM glosses'))
        con.executemany('INSERT INTO v2_glosses VALUES (?,?,?,?,?,?,?)',
                        [(r['gid'], r['category'], r['english'], r['thai'], r['alt_thai'] or None, r['source'],
                          v1.get(r['gid'])) for r in rows('work/gloss_thai.csv')])
        con.executemany('INSERT INTO v2_raw_files VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                        [(r['rid'], r['school'], r['folder'], r['cat'] or None, r['file'], num(r['size'], int), r['qhash'],
                          num(r['duration']), num(r['fps']), num(r['nb_frames'], int), num(r['width'], int),
                          num(r['height'], int), r['rotation'] or None, num(r['has_audio'], int), r['av_offset'] or None,
                          r['dup_group'] or None, int(r['use']), r['issues'] or None, r['src'], r['src_path'])
                         for r in rows('work/raw/ledger.csv')])
        lab = {r['clip']: ('aligned', r) for r in rows('work/v2_labels.csv')}
        for r in rows('work/v2_extra_labels.csv'):
            if r['clip'] in lab:
                sys.exit(f'{r["clip"]} is in both v2_labels.csv and v2_extra_labels.csv; nothing changed')
            lab[r['clip']] = ('extra', r)
        out, dups = [], []
        for c in rows('work/v2_clips.csv'):
            if c['status'] == 'dup':                                # second file of a same-name pair: no label row
                dups.append((c['clip'], c['src'], c['npz'], num(c['n_frames'], int)))
                continue
            if c['clip'] not in lab:
                sys.exit(f'{c["clip"]} (v2_clips.csv) has no V2 label row; nothing changed')
            t, r = lab.pop(c['clip'])
            gid = r['final_gid'] or None
            out.append((c['clip'], c['signer'], c['cat'] or None, c['status'], t, r['name_gid'] or None, gid, r['decision'],
                        label_state(r['decision'], gid), num(r['margin']), num(c['in_v1'], int),
                        r['v1_release_clip'] or None, r['review_flag'] or None, r.get('retake_of') or None,
                        c['src'], c['npz'], num(c['n_frames'], int)))
        if lab:
            sys.exit(f'{len(lab)} label rows have no clip in v2_clips.csv (e.g. {next(iter(lab))}); nothing changed')
        con.executemany('INSERT INTO v2_clips VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)', out)
        con.executemany('INSERT INTO v2_clip_duplicates VALUES (?,?,?,?)', dups)
        git = subprocess.run(['git', '-C', H, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True)
        meta = dict(built_at=time.strftime('%Y-%m-%d %H:%M:%S'), code_version=git.stdout.strip() or 'unknown',
                    **{f'sha256:{p}': h for p, h in hashes.items()})
        con.executemany('INSERT INTO v2_meta VALUES (?,?)', meta.items())
        con.commit()
    except BaseException:
        con.close(); os.remove(tmp); raise
    con.close()
    changed = [p for p in INPUTS if sha256(f'{H}/{p}') != hashes[p]]
    if changed:
        os.remove(tmp)
        sys.exit(f'inputs changed while building ({", ".join(changed)}); nothing changed, run again')
    os.replace(tmp, DB)
    n = {t: sqlite3.connect(DB).execute(f'SELECT count(*) FROM {t}').fetchone()[0]
         for t in ('v2_glosses', 'v2_raw_files', 'v2_clips', 'v2_clip_duplicates')}
    print(f'manifest V2 tables rebuilt: {n}')


if __name__ == '__main__':
    build()
