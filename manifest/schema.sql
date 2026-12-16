-- TSL-ONE-S manifest schema (Phase C). One SQLite file is the dataset; every video, pose file,
-- split and JSON is generated from it.
PRAGMA foreign_keys = ON;

-- Where a file was seen. One row per physical file in any copy (Desktop, G: release, G: raw,
-- lab PC, external drives). Files are never modified; this table only records them.
CREATE TABLE IF NOT EXISTS file_copies (
    copy_id      INTEGER PRIMARY KEY,
    location     TEXT NOT NULL,   -- 'desktop_working', 'gdrive_release', 'gdrive_raw', 'lab_pc', ...
    path         TEXT NOT NULL UNIQUE,
    size_bytes   INTEGER,
    mtime        TEXT,
    sha256       TEXT,            -- NULL until hashed (Drive files are hashed only after download)
    kind         TEXT,            -- 'raw', 'segment', 'clip', 'pose', 'json', 'csv', 'other'
    parsed_name  TEXT,            -- e.g. '01_01_0001' when the name follows the clip pattern
    seen_at      TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS ix_copies_sha ON file_copies(sha256);
CREATE INDEX IF NOT EXISTS ix_copies_name ON file_copies(parsed_name);

CREATE TABLE IF NOT EXISTS signers (
    signer_id    TEXT PRIMARY KEY,            -- '01'..'29' (V1); new IDs continue the sequence
    school       TEXT,
    province     TEXT,
    region       TEXT,
    hearing_status TEXT CHECK (hearing_status IN ('deaf', 'hard_of_hearing', 'hearing', NULL)),
    age_group    TEXT,
    gender       TEXT,
    handedness   TEXT CHECK (handedness IN ('right', 'left', 'mixed', NULL)),
    consent_face_visible INTEGER,             -- 1 = face may be shown unblurred
    notes        TEXT
);

CREATE TABLE IF NOT EXISTS categories (
    category_id  TEXT PRIMARY KEY,            -- '01'..'28'
    english      TEXT,
    thai         TEXT
);

CREATE TABLE IF NOT EXISTS glosses (
    gloss_id     TEXT PRIMARY KEY,            -- '0001'..'0309' (V1 numbering kept)
    category_id  TEXT NOT NULL REFERENCES categories(category_id),
    english      TEXT NOT NULL,
    thai         TEXT,
    expected_order_in_take INTEGER,           -- order on the recording prompt list
    in_v1_184    INTEGER NOT NULL DEFAULT 0,  -- 1 if part of the 184-gloss V1 release
    known_variants TEXT
);

-- One row per raw recording (a take: one signer, one category, many glosses).
CREATE TABLE IF NOT EXISTS raw_files (
    raw_id       INTEGER PRIMARY KEY,
    copy_id      INTEGER REFERENCES file_copies(copy_id),  -- the authoritative copy
    sha256       TEXT UNIQUE,
    school       TEXT,
    signer_id    TEXT REFERENCES signers(signer_id),
    category_id  TEXT REFERENCES categories(category_id),
    take_no      INTEGER,
    duration_s   REAL, fps REAL, width INTEGER, height INTEGER, n_frames INTEGER,
    recorded_at  TEXT,
    device       TEXT,
    has_audio    INTEGER,
    status       TEXT NOT NULL DEFAULT 'todo'
                 CHECK (status IN ('todo', 'segmented', 'aligned', 'reviewed', 'done', 'unusable')),
    notes        TEXT
);

-- One row per clip (V1 legacy clips and V2 clips alike).
CREATE TABLE IF NOT EXISTS clips (
    clip_id      TEXT PRIMARY KEY,            -- signer_cat_gloss[_take], e.g. '01_01_0001' or '01_01_0001_2'
    raw_id       INTEGER REFERENCES raw_files(raw_id),
    start_frame  INTEGER, end_frame INTEGER,  -- in raw_id's frame numbering
    signer_id    TEXT NOT NULL REFERENCES signers(signer_id),
    gloss_id     TEXT REFERENCES glosses(gloss_id),       -- NULL while unknown
    label_method TEXT NOT NULL CHECK (label_method IN ('legacy_v1', 'matched', 'manual')),
    match_confidence REAL,                    -- margin best vs 2nd best
    match_top3   TEXT,
    reviewer     TEXT, reviewed_at TEXT,
    review_decision TEXT CHECK (review_decision IN ('ok', 'relabel', 'reject', 'variant', 'review', NULL)),
    variant_note TEXT,
    crop_box     TEXT,                        -- 'x,y,w,h' in raw pixels
    blur         INTEGER NOT NULL DEFAULT 0,
    pipeline_version TEXT,
    v1_clip_id   TEXT,                        -- the V1 file name this clip was released as (traceability)
    notes        TEXT
);
CREATE INDEX IF NOT EXISTS ix_clips_gloss ON clips(gloss_id);
CREATE INDEX IF NOT EXISTS ix_clips_v1 ON clips(v1_clip_id);

-- Every label change, with evidence. The changelog of each release is generated from this.
CREATE TABLE IF NOT EXISTS label_changes (
    change_id    INTEGER PRIMARY KEY,
    clip_id      TEXT NOT NULL,
    release      TEXT NOT NULL,               -- e.g. 'v2.0'
    action       TEXT NOT NULL CHECK (action IN ('relabel', 'reject', 'review', 'variant', 'add')),
    old_gloss_id TEXT, new_gloss_id TEXT,
    confidence   TEXT, evidence TEXT, source TEXT,
    decided_by   TEXT, decided_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Splits are generated in code; this records the result and the seed.
CREATE TABLE IF NOT EXISTS splits (
    split_name   TEXT NOT NULL,               -- 'v1_original_signer_dependent', 'inter_signer', ...
    clip_id      TEXT NOT NULL REFERENCES clips(clip_id),
    subset       TEXT NOT NULL CHECK (subset IN ('train', 'val', 'test')),
    seed         INTEGER,
    PRIMARY KEY (split_name, clip_id)
);

-- Signer-independence check: must return zero rows for any split called signer-independent.
CREATE VIEW IF NOT EXISTS split_signer_overlap AS
SELECT s.split_name, c.signer_id, group_concat(DISTINCT s.subset) AS subsets
FROM splits s JOIN clips c USING (clip_id)
GROUP BY s.split_name, c.signer_id
HAVING count(DISTINCT s.subset) > 1;

CREATE TABLE IF NOT EXISTS releases (
    release      TEXT PRIMARY KEY,
    created_at   TEXT, code_version TEXT, n_clips INTEGER, n_glosses INTEGER, n_signers INTEGER,
    notes        TEXT
);
