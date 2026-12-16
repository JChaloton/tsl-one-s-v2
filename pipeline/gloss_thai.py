"""Thai word for each gloss ID, from 'ThSL Corpus for JSON.xlsx' (Thai, English pairs).

Pass 1: exact English name match anywhere in the corpus (unique matches only; this handles blocks that are in a
        different order, e.g. the countries at the end of the corpus).
Pass 2: between two matched anchors, if the number of unmatched gloss IDs equals the number of unused corpus rows,
        assign them in order (spelling differences such as 'Eyelash'/'Eyelashe', and the consonant/vowel block whose
        names are written in Thai letters).
Main Thai word: TSL_ONE_Glossary.xlsx (row number = gloss ID); the corpus words above become alternative spellings.

usage: gloss_thai.py OUT.csv
English names: release/gloss_name_fixes.csv overrides the label map (0197 Zero, 0272/0273 uncle/aunt).
Output: gid, category, english, thai, alt_thai ('|'-separated), source (glossary / corpus / none), corpus_english
Pass 3: Thai consonant names (category 07) from the standard alphabet names (not in the corpus).
"""
import csv, json, os, re, sys, collections
import openpyxl

H = os.path.expanduser('~/tsl-one-s-v2')
wb = openpyxl.load_workbook(f'{H}/ThSL Corpus for JSON.xlsx', read_only=True)
pairs = [(str(a).strip(), str(b).strip()) for a, b, *_ in wb.active.iter_rows(min_row=2, values_only=True) if a and b]
lab = json.load(open(os.path.expanduser('~/spoter-embeddings/data/tsl_one_id_to_label.json')))
gids = [f'{int(k) + 1:04d}' for k in sorted(lab, key=int)]
en = {g: lab[str(int(g) - 1)] for g in gids}
cat = {}
for r in csv.DictReader(open(f'{H}/work/v2_clips.csv')):
    if r['status'] == 'use' and r['gid'].isdigit():
        cat.setdefault(r['gid'], r['cat'])
norm = lambda s: re.sub(r'[^a-z0-9]', '', s.lower())

by_en = collections.defaultdict(list)
for j, (t, e) in enumerate(pairs):
    by_en[norm(e)].append(j)
match, used = {}, set()
for g in gids:                                              # pass 1
    js = by_en.get(norm(en[g]), [])
    if len(js) == 1 and js[0] not in used:
        match[g] = (js[0], 'name'); used.add(js[0])
# pass 2: walk the gloss list; fill runs of unmatched glosses between anchors
i = 0
while i < len(gids):
    if gids[i] in match:
        i += 1; continue
    k = i
    while k < len(gids) and gids[k] not in match:
        k += 1
    p = match[gids[i - 1]][0] if i > 0 else -1
    q = match[gids[k]][0] if k < len(gids) else len(pairs)
    free = [j for j in range(p + 1, q) if j not in used] if p < q else []
    if len(free) == k - i:
        for g, j in zip(gids[i:k], free):
            match[g] = (j, 'order'); used.add(j)
    i = k
# Thai consonants (category 07): standard alphabet names, '<letter> <word>' as read aloud
ALPHA = {'Gor Gai': 'ก ไก่', 'Kor Kai': 'ข ไข่', 'Kor Kwaii': 'ค ควาย', 'Kor Ra-Kung': 'ฆ ระฆัง', 'Tor Tao': 'ต เต่า',
         'Thor Thoong': 'ถ ถุง', 'Thor Tharn': 'ฐ ฐาน', 'Thor Phoo Thao': 'ฒ ผู้เฒ่า', 'Thor Mon-Tho': 'ฑ มณโฑ',
         'Tor Pa-Tuk': 'ฏ ปฏัก', 'Sor Sua': 'ส เสือ', 'Sor Saalaa': 'ศ ศาลา', 'Sor Rue Si': 'ษ ฤๅษี', 'Sor So': 'ซ โซ่',
         'Phor Phaan': 'พ พาน', 'Por Plaa': 'ป ปลา', 'Phor Pheung': 'ผ ผึ้ง', 'Phor Samphao': 'ภ สำเภา', 'Hor Heep': 'ห หีบ',
         'Hor Nok Hoog': 'ฮ นกฮูก', 'Bor Bai Mai': 'บ ใบไม้', 'Ror Rua': 'ร เรือ', 'Wor Whaen': 'ว แหวน', 'Dor Dek': 'ด เด็ก',
         'Dor Cha-Daa': 'ฎ ชฎา', 'For Fun': 'ฟ ฟัน', 'Fhor Fhaa': 'ฝ ฝา', 'Lor Ling': 'ล ลิง', 'Lor Chulaa': 'ฬ จุฬา',
         'Jor Jaan': 'จ จาน', 'Yor Yuk': 'ย ยักษ์', 'Yor Ying': 'ญ หญิง', 'Mor Maa': 'ม ม้า', 'Nor Nhoo': 'น หนู',
         'Nor Nayn': 'ณ เณร', 'Ngor Ngoo': 'ง งู', 'Tor Thaharn': 'ท ทหาร', 'Thor Thohng': 'ธ ธง', 'Chor Ching': 'ฉ ฉิ่ง',
         'Chor Chaang': 'ช ช้าง', 'Chor Cher': 'ฌ เฌอ', 'Or Aang': 'อ อ่าง'}
alpha = {g: ALPHA[en[g]] for g in gids if en[g] in ALPHA and g not in match}
# Main source: TSL_ONE_Glossary.xlsx (author's prompt list; row number = gloss ID). Corpus words and consonant
# names are kept as alternative spellings for matching speech (e.g. glossary 'พม่า', corpus 'เมียนมา').
gwb = openpyxl.load_workbook(f'{H}/TSL_ONE_Glossary.xlsx', read_only=True)
gloss = {}
for r in gwb.active.iter_rows(min_row=2, values_only=True):
    if isinstance(r[0], (int, float)) and r[1]:
        gloss[f'{int(r[0]):04d}'] = str(r[1]).strip()
# author corrections (release/gloss_name_fixes.csv): English name and, where the glossary had no row, the Thai word
fixes = {r['gloss_id']: r for r in csv.DictReader(open(f'{H}/release/gloss_name_fixes.csv'))}
for g, r in fixes.items():
    en[g] = r['v1_1_english']
    if g not in gloss:
        gloss[g] = r['thai'].split(' / ')[0]
# numbers (category 06) are written as digits in the glossary; speech may come out as digits or words
NUMWORD = {'0': 'ศูนย์', '1': 'หนึ่ง', '2': 'สอง', '3': 'สาม', '4': 'สี่', '5': 'ห้า', '6': 'หก', '7': 'เจ็ด', '8': 'แปด',
           '9': 'เก้า', '10': 'สิบ'}
sp = lambda t: re.sub(r'\s', '', t)
cat_main = collections.defaultdict(set)                     # an alternative must not be another gloss's word
for g in gids:
    if g in gloss:
        cat_main[cat.get(g, '')].add(sp(gloss[g]))
out = []
for g in gids:
    j, how = match.get(g, (None, 'none'))
    alts = []
    if j is not None and how == 'name':                     # order-filled corpus words can be wrong: not used
        alts.append(pairs[j][0])
    if g in alpha:
        alts.append(alpha[g])
    main = gloss.get(g, '')
    if main in NUMWORD:
        alts.append(NUMWORD[main])
    alts = [a for a in dict.fromkeys(alts) if sp(a) != sp(main) and sp(a) not in cat_main[cat.get(g, '')]]
    out.append(dict(gid=g, category=cat.get(g, ''), english=en[g], thai=main or (alts[0] if alts else ''),
                    alt_thai='|'.join(alts if main else alts[1:]), source='glossary' if main else ('corpus' if alts else 'none'),
                    corpus_english=pairs[j][1] if j is not None else ''))
with open(sys.argv[1], 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
c = collections.Counter(r['source'] for r in out)
print(f'{len(out)} glosses: {dict(c)}; with alternative spellings: {sum(1 for r in out if r["alt_thai"])}')
print('no Thai word:', [(r['gid'], r['english']) for r in out if r['source'] == 'none'])
