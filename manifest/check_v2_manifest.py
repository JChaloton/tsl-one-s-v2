"""Check that the manifest's V2 tables are current and consistent. Exit 0 = pass, 1 = fail.

usage: check_v2_manifest.py              check the manifest
       check_v2_manifest.py --selftest   alarm test: inject each fault into a copy and confirm the check catches it

FAIL (blocks): tables missing; built from inputs that have changed since (stale); a label that is not a known
gloss; a label state that contradicts its gloss (labelled without a gloss, or a gloss on a clip waiting for review);
a signer not in the signers table, or a signer that differs from the clip's signer folder (unless listed in
known_issues.csv); a signer in more than one subset of a split
called signer-independent.
NOTE (reported only): open items the pipeline already knows about - same-name file pairs, a signer with the same
gloss on two clips, a label from another category, glosses without a labelled clip, clips waiting for review.
"""
import csv, os, shutil, sqlite3, sys, tempfile

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB = f'{H}/manifest/tsl_one_s_manifest.sqlite'
sys.path.insert(0, f'{H}/manifest')
from build_v2_tables import INPUTS, sha256                      # same inputs and hash as the builder

TABLES = ('v2_glosses', 'v2_raw_files', 'v2_clips', 'v2_clip_duplicates', 'v2_meta')


def folder_signer(src):
    """School/SS/... -> SS (same rule as pipeline/v2_index.py)"""
    for x in (src or '').split('/')[1:-1]:
        if len(x) == 2 and x.isdigit():
            return x
    return ''


def known(kind):
    p = f'{H}/manifest/known_issues.csv'
    if not os.path.exists(p):
        return set()
    return {r['key'] for r in csv.DictReader(open(p, encoding='utf-8')) if r['kind'] == kind}


def check(db, home=H, quiet=False):
    """-> list of FAIL messages (empty = pass); prints FAIL and NOTE lines unless quiet."""
    con = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
    q = lambda s: con.execute(s).fetchall()
    fails, notes = [], []
    have = {r[0] for r in q("SELECT name FROM sqlite_master WHERE type IN ('table','view')")}
    miss = [t for t in TABLES if t not in have]
    if miss:
        return report([f'V2 tables missing: {", ".join(miss)}; run manifest/build_v2_tables.py'], [], quiet)
    meta = dict(q('SELECT key, value FROM v2_meta'))
    stale = [p for p in INPUTS if meta.get(f'sha256:{p}') != (sha256(f'{home}/{p}') if os.path.exists(f'{home}/{p}') else None)]
    if stale:
        fails.append(f'stale: {", ".join(stale)} changed after the V2 tables were built ({meta.get("built_at")}); '
                     'run manifest/build_v2_tables.py')
    bad = q('SELECT clip_id, final_gid FROM v2_clips WHERE final_gid IS NOT NULL '
            'AND final_gid NOT IN (SELECT gloss_id FROM v2_glosses)')
    if bad:
        fails.append(f'{len(bad)} label(s) not in the gloss list, e.g. {bad[:3]}')
    bad = q("SELECT clip_id, label_state, final_gid FROM v2_clips WHERE (label_state='labelled') != (final_gid IS NOT NULL)")
    if bad:
        fails.append(f'{len(bad)} clip(s) whose label state contradicts the gloss, e.g. {bad[:3]}')
    ok_signers = {r[0] for r in q('SELECT signer_id FROM signers')} | known('unknown_signer')
    bad = q('SELECT signer_id, count(*) FROM v2_clips GROUP BY 1')
    bad = [(s, n) for s, n in bad if s not in ok_signers]
    if bad:
        fails.append(f'clips of signer(s) not in the signers table: {bad} (a wrong signer breaks signer-independent '
                     'splits; fix the clip, or record it in manifest/known_issues.csv)')
    bad = [(c, sg, src) for c, sg, src in q('SELECT clip_id, signer_id, src_video FROM v2_clips')
           if folder_signer(src) and folder_signer(src) != sg and c not in known('signer_folder')]
    if bad:
        fails.append(f'{len(bad)} clip(s) whose signer differs from their signer folder, e.g. {bad[:3]} (a wrong signer '
                     'breaks signer-independent splits; fix pipeline/v2_index.py or record it in known_issues.csv)')
    for k in sorted(known('unknown_signer')):
        n = q(f"SELECT count(*), sum(label_state='labelled') FROM v2_clips WHERE signer_id='{k}'")[0]
        if n[0]:
            notes.append(f'known issue: {n[0]} clip(s) of signer {k} ({n[1] or 0} labelled); see known_issues.csv')
            if n[1]:
                fails.append(f'signer {k} (a known wrong signer) now has a labelled clip; fix the signer before it is used')
    bad = q("SELECT split_name, count(*) FROM split_signer_overlap WHERE split_name LIKE '%inter_signer%' "
            "OR split_name LIKE '%independent%' GROUP BY 1")
    if bad:
        fails.append(f'signer-independent split(s) with a signer in two subsets: {bad}')

    n = q('SELECT count(*) FROM v2_clip_duplicates')[0][0]
    settled = {r['clip'] for r in csv.DictReader(open(f'{home}/manifest/duplicate_decisions.csv', encoding='utf-8'))} \
        if os.path.exists(f'{home}/manifest/duplicate_decisions.csv') else set()
    open_ = [c for (c,) in q('SELECT clip_id FROM v2_clip_duplicates') if c not in settled]
    if open_:
        notes.append(f'{len(open_)} same-name file pairs wait for your choice; '
                     f'{n - len(open_)} settled (manifest/duplicate_decisions.csv)')
    n = q("SELECT count(*) FROM (SELECT 1 FROM v2_clips WHERE label_state='labelled' "
          "GROUP BY signer_id, final_gid HAVING count(*) > 1)")[0][0]
    if n:
        notes.append(f'{n} signer x gloss pairs labelled on more than one clip (repeat takes or a label error); '
                     "list: SELECT signer_id, final_gid, group_concat(clip_id) FROM v2_clips WHERE label_state='labelled' "
                     'GROUP BY 1,2 HAVING count(*)>1')
    n = q("SELECT count(*) FROM v2_clips c JOIN v2_glosses g ON g.gloss_id=c.final_gid "
          "WHERE c.label_state='labelled' AND g.category_id != c.category_id")[0][0]
    if n:
        notes.append(f'{n} labelled clip(s) carry a gloss of another category (a gloss reused across categories, or an error)')
    z = q('SELECT gloss_id FROM v2_gloss_coverage WHERE n_clips = 0')
    if z:
        notes.append(f'{len(z)} gloss(es) without a labelled clip: {[r[0] for r in z[:10]]}')
    st = dict(q('SELECT label_state, count(*) FROM v2_clips GROUP BY 1'))
    notes.append(f'clips: {st} (built {meta.get("built_at")}, code {meta.get("code_version")})')
    con.close()
    return report(fails, notes, quiet)


def report(fails, notes, quiet):
    if not quiet:
        for m in notes:
            print('  NOTE', m)
        for m in fails:
            print('  FAIL', m)
        print('RESULT:', 'FAIL' if fails else 'PASS')
    return fails


FAULTS = {                       # name -> SQL that breaks the copy in one way; the check must FAIL on each
    'unknown_gloss': "UPDATE v2_clips SET final_gid='9998' WHERE rowid=(SELECT min(rowid) FROM v2_clips WHERE label_state='labelled')",
    'labelled_without_gloss': "UPDATE v2_clips SET final_gid=NULL WHERE rowid=(SELECT min(rowid) FROM v2_clips WHERE label_state='labelled')",
    'gloss_while_in_review': "UPDATE v2_clips SET final_gid='0001' WHERE rowid=(SELECT min(rowid) FROM v2_clips WHERE label_state='pending_review')",
    'unknown_signer': "UPDATE v2_clips SET signer_id='77' WHERE rowid=(SELECT min(rowid) FROM v2_clips)",
    'signer_not_folder': "UPDATE v2_clips SET signer_id=CASE signer_id WHEN '05' THEN '06' ELSE '05' END WHERE rowid=(SELECT min(rowid) FROM v2_clips)",
    'stale_input': "UPDATE v2_meta SET value='0' WHERE key='sha256:work/v2_labels.csv'",
    'split_leak': "UPDATE splits SET subset=CASE subset WHEN 'train' THEN 'test' ELSE 'train' END WHERE rowid=(SELECT min(s.rowid) "
                  "FROM splits s WHERE s.split_name LIKE '%inter_signer%')",
    'tables_missing': 'DROP TABLE v2_meta',
}


def selftest():
    if check(DB, quiet=True):
        print('the real manifest fails the check; fix that first (run without --selftest)'); return 1
    bad = []
    with tempfile.TemporaryDirectory() as d:
        for name, sql in FAULTS.items():
            cp = f'{d}/m.sqlite'
            shutil.copy2(DB, cp)
            con = sqlite3.connect(cp); n = con.execute(sql).rowcount; con.commit(); con.close()
            caught = bool(check(cp, quiet=True))
            print(f'  {"ok    " if caught else "MISSED"} {name}' + ('' if n else '  (the fault changed no row!)'))
            if not caught or not n and sql.startswith('UPDATE'):
                bad.append(name)
    print('SELFTEST:', 'FAIL ' + ', '.join(bad) if bad else 'PASS')
    return 1 if bad else 0


if __name__ == '__main__':
    if '--selftest' in sys.argv:
        sys.exit(selftest())
    sys.exit(1 if check(DB) else 0)
