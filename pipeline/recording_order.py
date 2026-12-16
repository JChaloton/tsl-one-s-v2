"""The order in which the glosses of a category were announced in the recordings of a school.

Most schools followed the prompt list in gloss-ID order (alphabetical). Some recorded the Provinces (category 19) by
REGION (Bangkok, Nonthaburi, Pathum Thani, Nakhon Nayok, Prachinburi, ...).
On those takes every step that uses the gloss-ID order is wrong:
  raw_words   monotonic word-to-gloss alignment drops or misassigns the announcements, and fills a silent announcement
              with the gloss "between" its neighbours (a positional guess)
  raw_slots   splits a window at a "skipped" gloss (next heard gloss 2-4 IDs later)
For a (school, category) marked 'none' no order is assumed: each heard word gets its best gloss on its own (with the
usual similarity and ambiguity rules), nothing is inferred from neighbours and no window is split for a skip.
Evidence (2026-12-08): spoken announcements of all cameras at both schools follow the regional script; the Chonburi
Desktop Provinces clips (named by position in gloss-ID order) agree with the heard word for 5 of 70 names, and the
pose matcher ranks their names first for 7% (34% for Provinces at other schools).
"""

NONE, ALPHABETICAL = 'none', 'alphabetical'

ORDER = {
    ('13.01.2025_Sot_Chon_720p', '19'): NONE,      # regional script, all 3 cameras
    ('15.01.2025_Setsatian', '19'): NONE,          # regional script, all 3 cameras
}


def mode(school, cat):
    return ORDER.get((school, str(cat).zfill(2)), ALPHABETICAL)


def ordered(school, cat):
    """True when the announcements of this school and category follow gloss-ID order."""
    return mode(school, cat) == ALPHABETICAL


if __name__ == '__main__':
    for (s, c), m in sorted(ORDER.items()):
        print(f'{s} cat {c}: {m}')
