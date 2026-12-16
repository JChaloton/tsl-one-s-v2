-- TSL-ONE-S V2 tables in the same manifest (tsl_one_s_manifest.sqlite). The V1 tables (clips, glosses,
-- splits, ...) are left exactly as the V1 manifest has them. These tables are rebuilt from the V2 working
-- tables by build_v2_tables.py after every passing review update; check_v2_manifest.py checks that they match.
DROP VIEW IF EXISTS v2_gloss_coverage;
DROP TABLE IF EXISTS v2_meta;
DROP TABLE IF EXISTS v2_clip_duplicates;
DROP TABLE IF EXISTS v2_clips;
DROP TABLE IF EXISTS v2_raw_files;
DROP TABLE IF EXISTS v2_glosses;

-- All ~2,000 glosses of the prompt list (work/gloss_thai.csv). IDs are the V1 IDs extended (0001..0309 are the
-- same glosses as table glosses; only some English names differ: digits, and the family-term fixes).
CREATE TABLE v2_glosses (
    gloss_id     TEXT PRIMARY KEY,
    category_id  TEXT NOT NULL,
    english      TEXT,
    thai         TEXT,
    alt_thai     TEXT,
    source       TEXT,
    v1_english   TEXT                          -- the name in table glosses, if it is a V1 gloss
);

-- Every original recording (work/raw/ledger.csv, made by pipeline/raw_probe.py). Keyed by the path relative to
-- the raw folder (school/category/file), never by the file name alone (328 names repeat).
CREATE TABLE v2_raw_files (
    rid          TEXT PRIMARY KEY,
    school       TEXT NOT NULL,
    folder       TEXT,
    category_id  TEXT,
    file         TEXT NOT NULL,
    size_bytes   INTEGER,
    qhash        TEXT,                         -- head/tail hash (not a full sha256)
    duration_s   REAL, fps REAL, n_frames INTEGER, width INTEGER, height INTEGER, rotation TEXT,
    has_audio    INTEGER,
    av_offset    TEXT,
    dup_group    TEXT,
    use          INTEGER NOT NULL,             -- 0 = excluded (duplicate folder, recorded decision)
    issues       TEXT,
    src          TEXT,                         -- G = Google Drive raw folder, E = external drive
    src_path     TEXT
);

-- Every processed (Desktop) clip and its V2 label (work/v2_clips.csv + v2_labels.csv + v2_extra_labels.csv).
CREATE TABLE v2_clips (
    clip_id      TEXT PRIMARY KEY,
    signer_id    TEXT NOT NULL,
    category_id  TEXT,
    status       TEXT NOT NULL,                -- use / unnamed / need_proc / placeholder / dup (v2_clips.csv)
    label_table  TEXT NOT NULL CHECK (label_table IN ('aligned', 'extra')),
    name_gid     TEXT,                         -- the gloss in the file name
    final_gid    TEXT REFERENCES v2_glosses(gloss_id),   -- NULL = no label yet (review) or not a clip of its own
    decision     TEXT NOT NULL,                -- keep / auto / v1_link / reviewed / spoken (spoken word + aligner) / review / retaken / v1_reject / v1_retaken
    label_state  TEXT NOT NULL CHECK (label_state IN ('labelled', 'pending_review', 'no_label')),
    margin       REAL,
    in_v1        INTEGER,
    v1_release_clip TEXT,
    review_flag  TEXT,
    retake_of    TEXT,
    src_video    TEXT,
    npz          TEXT,
    n_frames     INTEGER
);
CREATE INDEX ix_v2_clips_gloss ON v2_clips(final_gid);
CREATE INDEX ix_v2_clips_signer ON v2_clips(signer_id);

-- The second file of a same-name pair (status 'dup' in v2_clips.csv: 13 .mov/.mp4 pairs and 10 signer-25 clips also
-- in "Need processing"). Not a clip of its own until the author decides which copy to keep; the other copy is in v2_clips.
CREATE TABLE v2_clip_duplicates (
    clip_id      TEXT NOT NULL,
    src_video    TEXT PRIMARY KEY,
    npz          TEXT,
    n_frames     INTEGER
);

-- When and from what the tables were built (input hashes: the check refuses tables older than their inputs).
CREATE TABLE v2_meta (key TEXT PRIMARY KEY, value TEXT);

-- Labelled clips and signers per gloss (how complete each gloss is).
CREATE VIEW v2_gloss_coverage AS
SELECT g.gloss_id, g.category_id, g.english,
       count(c.clip_id) AS n_clips, count(DISTINCT c.signer_id) AS n_signers
FROM v2_glosses g LEFT JOIN v2_clips c ON c.final_gid = g.gloss_id AND c.label_state = 'labelled'
GROUP BY g.gloss_id;
