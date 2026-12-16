"""Index of all V2 clips (processed Desktop clips only) -> work/v2_clips.csv

One row per pose file (pose_v2/ and pose_v2_dups/). Columns:
  clip      file stem (e.g. 01_01_0001, 01_01_0002_2, 01_08_00306_1)
  signer, cat, gid    parsed from a clean name SS_CC_GGGG[_n]; otherwise signer = the signer folder (School/SS/)
  gloss     English gloss from the 1,986-gloss list (gloss ID = list index + 1)
  cat_name  category folder name
  src       source video (path inside desktop_copy)
  status    'use'          clean name, main folder, preferred copy
            'dup'          second copy of a name (.mov twin or Need processing copy)
            'need_proc'    in a 'Need processing' folder
            'placeholder'  gloss 9999
            'unnamed'      not a clean SS_CC_GGGG name (never renamed)
            'gloss_cat'    gloss ID not in that category's range of the gloss list
  n_frames, in_v1
"""
import csv, glob, json, os, re, collections
import numpy as np

H = os.path.expanduser('~/tsl-one-s-v2')
lab = json.load(open(os.path.expanduser('~/spoter-embeddings/data/tsl_one_id_to_label.json')))
gloss = {f'{int(k) + 1:04d}': v for k, v in lab.items()}
cats = {}
for line in open(os.path.join(H, 'pipeline', 'categories.txt')):
    n, name = line.strip().split('_', 1)
    cats[f'{int(n):02d}'] = name
v1 = set()
for g in json.load(open(os.path.expanduser('~/tsl-one-s-dataset-json/tsl_one_s_dataset_i3d.json'))):
    v1 |= {'_'.join(i['video_id'].split('_')[:3]) for i in g['instances']}
v1 |= {r['v1_clip'] for r in csv.DictReader(open(os.path.join(H, 'release', 'split_inter_signer.csv')))}

CLEAN = re.compile(r'^(\d\d)_(\d\d)_(\d{4})(?:_(\d+))?$')


def folder_signer(src):
    """the signer folder of a clip (School/SS/...): used when the file name is not a clean SS_CC_GGGG name. A bare
    name such as '60.mp4' or '09.mp4' is not a signer number ."""
    for x in src.split('/')[1:-1]:
        if len(x) == 2 and x.isdigit():
            return x
    return ''
rows = []
for f in sorted(glob.glob(f'{H}/pose_v2/*/*.npz')) + sorted(glob.glob(f'{H}/pose_v2_dups/*/*.npz')):
    z = np.load(f)
    src = str(z['src']).replace('desktop_copy/', '')
    stem = os.path.basename(f)[:-4]
    m = CLEAN.match(stem)
    s, c, g = (m.group(1), m.group(2), m.group(3)) if m else ('', '', '')
    rows.append(dict(clip=stem, signer=s or folder_signer(src) or (stem[:2] if stem[:2].isdigit() else ''), cat=c, gid=g,
                     gloss=gloss.get(g, ''), cat_name=cats.get(c, ''), src=src, npz=os.path.relpath(f, H),
                     n_frames=int(z['n_frames']), in_v1=int(stem in v1), dups='pose_v2_dups' in f))

# gloss-ID range per category, from clean main-folder clips: most common category for each ID
idcat = collections.defaultdict(collections.Counter)
for r in rows:
    if r['gid'] and r['gid'] != '9999':
        idcat[r['gid']][r['cat']] += 1

# preferred copy per name: main folder over Need processing, .mp4 over .mov
byname = collections.defaultdict(list)
for r in rows:
    byname[r['clip']].append(r)
for name, rs in byname.items():
    rs.sort(key=lambda r: ('need processing' in r['src'].lower(), r['src'].lower().endswith('.mov')))
    for i, r in enumerate(rs):
        if not r['gid']:
            r['status'] = 'unnamed'
        elif i > 0:
            r['status'] = 'dup'
        elif 'need processing' in r['src'].lower():
            r['status'] = 'need_proc'
        elif r['gid'] == '9999':
            r['status'] = 'placeholder'
        elif r['gid'] not in gloss:
            r['status'] = 'gloss_cat'
        else:
            r['status'] = 'use'
    for r in rs:
        del r['dups']

out = os.path.join(H, 'work', 'v2_clips.csv')
with open(out, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
st = collections.Counter(r['status'] for r in rows)
use = [r for r in rows if r['status'] == 'use']
print(out, len(rows), 'pose files;', dict(st))
print('usable:', len(use), 'clips,', len({r['signer'] for r in use}), 'signers,', len({r['cat'] for r in use}), 'categories,',
      len({(r['cat'], r['gid']) for r in use}), 'category+gloss pairs')
shared = {g: c for g, c in idcat.items() if len(c) > 1}
print('gloss IDs used in more than one category:', len(shared), {g: dict(c) for g, c in list(shared.items())[:12]})
