"""Shared rules for retakes (a sign recorded again because the first take was the wrong sign).

How retakes were recorded (author, 2026-12-06): when the signer made the wrong sign, the author recorded that one
sign again as a single short clip, right after (a separate camera file in the originals).
  - Processed clips: a retake the author has already looked at is named SS_CC_GGGG_n (n = 1, 2, ...) next to the
    first take SS_CC_GGGG. A retake the author has not looked at has an ordinary name, often the next gloss number
    by position, so it can only be found from the originals.
  - Originals: camera names only (IMG_0094, MAH00297, 20250408_03141S03, ...). A retake is a file with one
    announced word; its first take is in an earlier file of the same camera.
"""
import re

SUFFIX = re.compile(r'^(\d\d)_(\d\d)_(\d{4})_(\d+)$')
CAM = re.compile(r'^(?P<pre>.*?)(?P<num>\d+)(?P<post>S\d\d)?(?:_\d{4})?(?:_720p)?\.[A-Za-z0-9]+$')


def suffix_retake(clip):
    """'01_17_0529_1' -> ('01_17_0529', 1); placeholders (9999) and plain names -> None."""
    m = SUFFIX.match(clip)
    if not m or m.group(3) == '9999' or int(m.group(4)) < 1:
        return None
    return f'{m.group(1)}_{m.group(2)}_{m.group(3)}', int(m.group(4))


def camera(fname):
    """camera series and number of an original: 'IMG_0094_720p.mp4' -> ('IMG_|', 94);
    '20250408_03141S03_0919_720p.mp4' -> ('20250408_|S03', 3141). None if there is no number."""
    m = CAM.match(fname)
    if not m:
        return None
    return f"{m.group('pre')}|{m.group('post') or ''}", int(m.group('num'))


def matched(rows):
    """raw_match rows that carry a gloss (heard word, uncertain word, or unheard segment labelled from neighbours)."""
    return [r for r in rows if r['gid'] and (r['kind'] in ('word', 'uncertain') or r['kind'] == 'unheard')]


def single_word_files(match_rows):
    """{file: gid} for originals in which exactly one gloss was announced (retake candidates)."""
    by = {}
    for r in matched(match_rows):
        by.setdefault(r['file'], set()).add(r['gid'])
    return {f: next(iter(g)) for f, g in by.items() if len(g) == 1}


def first_take_file(retake_file, gid, words_by_file):
    """the nearest earlier file of the same camera in which gid was announced -> (file, n_candidates_same_distance)."""
    c = camera(retake_file)
    if not c:
        return None
    best = None
    for f, gids in words_by_file.items():
        cf = camera(f)
        if f == retake_file or not cf or cf[0] != c[0] or cf[1] >= c[1] or gid not in gids:
            continue
        if best is None or cf[1] > camera(best)[1]:
            best = f
    return best
