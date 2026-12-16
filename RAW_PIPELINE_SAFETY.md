# Cutting V2 from the original recordings: safety design (2026-12-06)

Goal: every sign in the original recordings (about 30,000 clips, about 2,000 glosses, 29 signers) becomes one V2 clip with
a label that can be trusted and traced back to its original file and frames. The existing processed clips are kept
wherever the spoken word confirms them; new clips are cut only where none exists, where one is merged, or where
one is disputed.

The design follows three rules, as for an aircraft:

1. **No single point of failure for a label.** A label is accepted automatically only when **two independent
   sources** agree (the spoken word and the cross-signer pose matcher; or the spoken word and an existing clip whose
   label was already confirmed). One source alone, or two sources that disagree, always goes to the author.
2. **Every automatic step has a check that catches its failure mode, and every check is tested.** The checks are run
   on data with known answers and on data with deliberately injected faults ("alarm test"). A check that does not
   fire on its injected fault blocks the run.
3. **Fail closed.** When a check cannot run (missing input, unreadable file, changed source), the item goes to the
   author or the run stops. Nothing is accepted by default.

Nothing in this pipeline changes the originals on G: or the processed clips on the Desktop copy.

## Sources of a label and why they are independent

| Source | What it knows | How it fails | Independent of |
|---|---|---|---|
| **A. Spoken word** (Whisper on the camera's own sound) | which gloss the author announced before the sign | misheard word; chatter taken for a word; a missed word; the signer signs something other than what was announced | position in the recording; the pose |
| **B. Spoken word heard by another camera** of the same session | the same announcement through another microphone | the same as A, but the errors of two microphones/transcripts are largely independent | A's recogniser errors |
| **C. Cross-signer pose matcher** (the sign compared with other signers' confirmed clips of each gloss) | what the sign looks like | weak for signs that differ mainly in handshape (Chonburi pilot: true gloss top-1 67%, top-3 80%), so it is only a veto (not top 3 → review), never the second source | the sound; the position |
| **D. Existing processed clip at the same place** (located in the original by pose) | the label the clip has now (V1 name, aligner, review) | positional naming (a shift error) | the sound |
| **E. The author** in the review page, with sound | everything | fatigue, a misclick | — (checked by hidden known-answer items and by re-validation) |

Auto-accept rules (anything else goes to review, with the reasons listed):

- **Keep an existing clip**: located clearly in the original (margin check), its current label is confirmed (not in
  review), A agrees with it, and the file's pose has no frame-count problem (D was placed with that pose).
- **New clip**: A is a clearly heard word (similarity ≥ 0.6, not ambiguous with another gloss of the category),
  **B agrees** (another camera's microphone heard the same gloss at the same moment), C ranks A's gloss in the top 3,
  the cut passes every cut check, and the file's signer is confirmed.
  *Changed after the Chonburi pilot (2026-12-06):* the rule was "C top 3 and B not disagreeing". The alarm test
  showed a misheard word (ปู่ 0262 heard as 0264) accepted with no other camera present: on known answers C ranks the
  true gloss first only 67% of the time and in its top 3 80%, and similar signs share its top 3, so C is not a second
  independent source on its own.
- Never automatic: a label inferred only from neighbours (an unheard announcement), a retake or first take, a gloss
  the signer already has elsewhere, anything in a school that failed its known-answer gate, and a random audit sample
  of 3% of the items that would have been accepted (to measure the real error rate of the automatic path; reported in
  the paper).

## Failure modes and safeguards

"Detection" lists the checks; at least two for anything that can produce a wrong label.

### Step 0. Reading and inventory (`raw_probe.py` → `work/raw/ledger.csv`, `work/raw/probe_issues.csv`)

| What can go wrong | Effect | Detection / prevention | Response |
|---|---|---|---|
| An original is changed or deleted | data loss | G: mounted read-only; every script refuses to run on a writable mount | stop |
| An original changes after it was processed (re-sync, re-export) | cuts point to the wrong frames | size + mtime + head/tail hash recorded at probe time and re-checked before every later step and at save time | stop that file; re-run its steps |
| **Two files with the same name** in one school (328 cases, e.g. `IMG_0030.MOV` in 5 Setsatian categories) | the pose or transcript of one file used for another | every file is keyed by its full relative path (school/category/file), never by its name; the old name-keyed pose folder is re-keyed by the path stored inside each pose file; a check refuses two inputs that resolve to the same key | stop |
| **The same recording in two places** (a whole duplicate folder: `Sot_Chaiyaphum_720p` is an older copy of `06-07.02.2025_Sot_Chaiyaphum_720p`, 354 of 356 files identical; 448 groups of same-size files) | the same sign twice in the dataset (train/test leak) | head/tail hash + size + duration groups; duplicates are listed and only one copy is processed; the duplicate folder is excluded by a recorded decision; a final check refuses two clips with the same pose | author decides the few that differ |
| A file outside any category folder (loose files at the school root, `From Broken SD card Songkhla`) | no word list to match against | listed; the transcript is matched against all categories and the best category is proposed | author confirms the category |
| A file in the wrong category folder | every word matched to the wrong list | per file, the confident words are matched against every category; if another category fits clearly better, the file is flagged | author |
| Variable frame rate, an edit list or a start-time offset | frame numbers of pose, preview and render disagree (cut off by a few frames) | probe records avg/real frame rate, start time and packet count; the pose file's frame count must equal the probe's packet count; preview and render are checked frame by frame against the pose (see Step 6) | the file goes to review, never auto |
| Rotated phone video | pose on a rotated image | rotation tag recorded; such files are flagged | review |
| No sound track | no spoken word | flagged; labels can come only from D + C, so never automatic | review |
| A read fails half-way (Drive streaming) | a truncated pose or transcript looks like a short recording | frame count and duration compared with the probe; mismatch → redo | redo, then stop |
| C: fills up from the Drive cache | system trouble | free space checked before each file; stop below 30 GB | stop |

### Step 1. Speech recognition (`raw_asr.py`)

| What can go wrong | Detection | Response |
|---|---|---|
| A misheard word matches the wrong gloss | similarity threshold; B (other camera) must not disagree; C must confirm; the spoken word is played in the review page | review |
| A word missed entirely | every voice segment without a word is kept as "unheard"; a label inferred from neighbours is **never** automatic (this was positional labelling) | review |
| Whisper invents text (known hallucinations on silence, repeated phrases) | words outside voice segments are dropped; repeated identical tokens and known hallucination phrases are flagged | junk |
| Chatter that sounds like a gloss | order alignment to the prompt list; C must confirm | review |
| Two glosses of a category sound alike (homophones, short words like ตา/ป้า) | the gloss list is checked for pairs with similar spoken forms; words matching such a pair are marked ambiguous and never automatic | review |
| Different model or settings between runs | model name and parameters stored in every transcript; a mixed set is refused | stop |

### Step 2. Which signer is in each file (`raw_signer.py`)

| What can go wrong | Effect | Detection | Response |
|---|---|---|---|
| A file given to the wrong signer | wrong signer ID, signer-independent split broken | (1) existing clips of the signer located in this file with a clear margin; (2) the same camera series and date as other files of that signer; the two must agree; a file in which clips of two signers are located is flagged | author confirms each group from a thumbnail |
| A never-cut signer | no existing clips to locate | V1 release clips of these signers are located where they exist; otherwise the group has no proposal | author names the signer for each group |
| Two people in the frame, or the tracker jumps to another person | the pose follows the wrong person | sudden jumps in shoulder position/width are flagged per cut | review |

### Step 3. Locating existing clips in the originals (`raw_locate.py`)

| What can go wrong | Detection | Response |
|---|---|---|
| A clip located at the wrong place | margin to the second-best place (in any file) must be clear; frame count of the location equals the clip's | unclear → the clip is not used to confirm anything |
| Two existing clips at the same place (the same footage under two names) | overlap check between located clips | review (duplicate) |
| An existing clip that contains several signs | its location spans several announcements | review; re-cut |

### Step 4. Cutting (`raw_cut.py`)

| What can go wrong | Detection | Response |
|---|---|---|
| A cut inside a sign | cuts only at rest; a sign still moving at the window edge is flagged | review |
| Two signs in one cut (missed announcement, false start, repeat) | more than one movement in the window → flagged | review |
| No sign after a word | flagged | review |
| The sign runs into the next announcement, or starts during the announcement | flagged | review |
| Unusual length (vs the category median) | flagged below 0.4× or above 2.5× | review |
| Hands poorly tracked | share of frames with hands < 60% → flagged (C unreliable) | review |

### Step 5. Deciding the label (`raw_verdict.py`)

The auto-accept rules are above. In addition:

| What can go wrong | Detection | Response |
|---|---|---|
| **A whole file shifted by one gloss** (a positional shift) | A is position-free; D and A disagree on every slot → each slot goes to review, grouped; C must confirm each auto label | review as a group |
| The signer signed a different gloss than announced | C does not confirm → review; the reviewer sees and hears both | review |
| A gloss accepted twice for one signer (not a retake) | per signer × category uniqueness check | review both |
| A gloss of the prompt list never found for a signer | completeness report per signer × category | listed for the author (missing sign, or not recorded) |
| The automatic path is worse than it looks | 3% random audit sample sent to review blind; the measured error rate is reported | if any audit item is wrong, the gate is lowered for that school and its auto items are re-checked |

### Step 6. Review in the app (Originals mode)

| What can go wrong | Detection | Response |
|---|---|---|
| Accepting without looking | the cut must be played (70% of its frames) and the announcement before it must be heard; the save button stays off until then | blocked |
| Fatigue / misclick | hidden known-answer items (clips with confirmed labels) mixed into the queue; the reviewer's accuracy on them is shown on the summary and if it drops, the session's decisions are flagged for a second look | flagged |
| The page or the proposals are stale | every save carries the page version, the proposal version and the source fingerprint; a mismatch is refused with a reload banner | refused |
| The preview video does not match the pose frames | the preview is checked (frame count and start) before use | the item cannot be saved |
| Two browser tabs save different decisions | decisions are appended with time; the latest counts; a warning is shown when a newer decision exists | warning |

### Step 7. Release (render + manifest, after review)

| What can go wrong | Detection | Response |
|---|---|---|
| Off-by-one frames, the wrong file | pose re-extracted from every rendered clip and compared with the source frames (frame count and distance) | stop |
| Sound left in (the spoken word gives away the label) | ffprobe: no audio stream | stop |
| A face that must be blurred is not | checked against the list of signers to blur | stop |
| A clip without a source or a duplicate | one manifest check: every clip has an original, frames, hash, label source (auto rule or reviewer); no two clips share frames of one original; splits checked for signer overlap | stop |

## Alarm tests (`raw_selftest.py`)

Run before each school and after any change to the pipeline. Each fault is injected into real data of a school
whose answers are known; the run passes only if every injected fault is caught (goes to review or stops the run)
and **no** wrong label is accepted automatically.

1. Spoken words shifted by one gloss in a file.
2. A file moved to the wrong category.
3. A file given to the wrong signer.
4. Existing clip labels shifted by one (a positional shift).
5. A pose file truncated (a broken read).
6. An original changed after processing (fingerprint).
7. Two files with the same name in different categories.
8. A word replaced by a similar-sounding gloss of the same category.
9. The same recording in two folders.

## Known-answer gate (`raw_gate.py`)

Before anything in a school is accepted automatically, the spoken-word labels are compared with the existing clips
whose labels were already confirmed (V1-linked or kept by the aligner and the matcher). The school passes if the
spoken word agrees on ≥ 95% of the clearly located clips and the cut boundaries overlap well (IoU ≥ 0.5 in ≥ 90%).
A school that fails sends everything to review.

## Answers from the author (2026-12-06)

- Every announcement in every school is the author's own voice (so one voice model / one set of voice references serves
  all schools).
- Retakes and first takes always go to review.

## Open questions for the author

1. `Sot_Chaiyaphum_720p` looks like an older copy of `06-07.02.2025_Sot_Chaiyaphum_720p` (354 of 356 files identical;
   2 files differ in size). The pipeline uses only the `06-07…` folder unless you say otherwise. The differing files
   are listed for you.
2. Loose files at a school's root and `From Broken SD card Songkhla`: the category is proposed from the words; you
   confirm.


## Pilot findings (Chonburi, Sports + Family, 2026-12-06)

The alarm test failed 4 of 10 on its first run; each failure was a real gap or a test that did not test:

| Test | What it showed | Fix |
|---|---|---|
| similar_word | a misheard word accepted with only A + C top 3 | a new cut needs B to agree (above) |
| truncated_pose | "keep" ignored a frame-count problem of the file | pose problems block keep too |
| e_swapped | a fixed camera films the same room: 4 wrong E:/G: pairs passed duration + picture | third check: the sound track (true pairs 0.98-1.00, wrong ≤ 0.82; threshold 0.95) |
| source_changed | the test changed a file the run did not read | test picks a file the run uses |
| (test itself) | word choice used Python's per-run `hash()`: the test differed every run | crc32: the same faults every run |
| (sync) | retake files of the same camera were "paired" with scores above 1 | never pair one camera with itself; Pearson over the overlap only; new test sync_same_camera |

## Desktop review items accepted by the spoken word (author decision 2026-12-07)

Of the first 147 gloss decisions in the Desktop review, 146 chose the aligner's proposal (shifted runs: 91 of 93).
So a Desktop review item is now accepted without review (decision `spoken`) when the spoken word in the original
agrees with the aligner's current proposal. These are two independent sources: the aligner uses pose and recording
order, the spoken word uses neither. Rules in `pipeline/spoken_confirm.py` (run by the Exit button's update):

- the slot that holds the clip may have no objection in the verdict except that the clip's own label is in review:
  the school gate, a confirmed signer, a clear word, no disagreeing camera, clear placement, no retake, not long, no
  shared footage and no file or pose problems are all still required;
- not decided by the author (`unsure` included), no review flag, no retake group, the signer has no other clip with
  that gloss, and the original is unchanged since it was probed;
- a fixed 3% stays in review, unmarked (blind audit). If the author's answer differs from the spoken word on any
  audit clip, or on any decided clip that would have been eligible, the school is blocked: nothing there is
  accepted and every earlier acceptance goes back to review on the next update. The Exit dialog says so;
- `spoken` labels are never references or known answers (matcher, gate, keep rule), so the spoken word never
  checks itself. Alarm test: `spoken_confirm.py --selftest` (25 faults), also run by `check_all.py`.
