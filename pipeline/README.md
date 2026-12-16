# V2 pipeline (processed clips only)

**Check everything:** `~/miniconda3/envs/video_trim_gpu/bin/python pipeline/check_all.py` (quick, ~1 min, safe any
time) or `... check_all.py --full` (adds the slow known-answer tests). PASS/FAIL per check; log `work/check_all.log`.
**Manifest:** the V2 tables (`v2_glosses`, `v2_raw_files`, `v2_clips`) are rebuilt by `manifest/build_v2_tables.py`
after every passing review update (Exit button), and checked by `manifest/check_v2_manifest.py`.
**Environments:** pinned in `env/` (see `env/README.md`). **Git:** every review update commits a snapshot first.

Source: `~/tsl-one-s-v2/desktop_copy/`, a verified copy of the processed clips (32,859 files). The source folder itself is never
touched. Folders such as `desktop_copy/`, `pose_v2/`, `work/` and `audit_v2/` exist only on the working computer.

## Step 1: pose once (`extract_v2.py`)
Output `~/tsl-one-s-v2/pose_v2/<signer>/<clip>.npz` (pose 33x4, lh/rh 21x3, float16, + fps/size/src).
Chosen setting (test on 60 Country clips, 2026-12-04):

| mode | clips/min (5 workers) | hand frames vs holistic1 | mean landmark diff |
|---|---|---|---|
| holistic1 full 720p | 25.2 | — | — |
| holistic1 @480p  **(used)** | 27.7 | +0.2% | 0.0015 |
| pose+hands (no face) | 29.8 | -6.3% | 0.0023 |

8 workers was not faster (CPU-bound). Full run: ~32,841 videos, ~20 h; restartable (skips finished clips).
Log: `work/extract_v2_full.log`.

## Full run result (finished 2026-12-05 02:44)

- 32,841 videos in the Desktop copy → 32,818 files in `pose_v2/` (1.1 GB). No unreadable videos.
- 23 videos share a file name with another video (13 `.mov`/`.mp4` pairs; 10 clips that also exist in `Need processing/`). Output is named by clip name only, so the second copy was
  skipped; those 23 were extracted separately into `pose_v2_dups/` (list: `work/dup_todo.txt`).
  Which copy of each pair to keep is part of the leftover clean-up step.
- Progress log: `work/extract_v2_full.log`.

## Label check and relabelling (2026-12-05)

Order: `v2_index.py` → `match_v2.py` (screening) → `pairwise_v2.py` →
`link_release.py` → `retakes.py` → `align_v2.py audit_v2/pairwise audit_v2/full/align.csv --skip 0.2 --prior 0.1` →
`validate_align.py` → `selftest_shift.py` → `finalize_v2.py audit_v2/full/align.csv work/v2_labels.csv` → `review_queue.py` →
`../review/build_review.py`; after review `validate_retakes.py`.

Shift self-test (2026-12-06): `selftest_shift.py [--cats ..] [--k 1,4,7,8,12]` takes clean takes, drops K clips and
renames the rest by position (a positional shift), and checks that the aligner gets the true labels back
(→ `work/selftest_shift.csv`). Run it after any change to `align_v2.py` or its penalties. Pass: `silent_wrong` and
`left_as_named` are 0 everywhere. First run (43 takes): K=7–8 in mid-take 91–92% correct, 45% auto; near the end
of a take ~82% correct, ~30% auto; no wrong label passed as auto.

Retakes (2026-12-06): a sign recorded again as a single clip because the first take was the wrong sign. It is tied
to its first take and gets the slot's gloss; the first take gets `retaken` (see `retake_lib.py`, `review/README.md`).
`align_v2.py --no-retakes` gives the old result. Old outputs: `work/backup_pre_retake/`.
`raw_cut.py` marks retake files in the originals (one announced word) and the first take they replace.
Extra clips (un-renamed segments, 9999 placeholders, Need processing): `extra_dist.py audit_v2/extra_dist` →
`label_extra.py work/v2_extra_labels.csv` (auto threshold 0.3) → `validate_extra.py`; contact sheets with
`spotcheck_extra.py` (uses `work/linkdir_all/`, symlinks to every clip).

Review tool: `review/` (local web page, see `review/README.md`): `build_review.py` → `serve.py` → decisions in `review/decisions.csv`.

## Learning from your decisions (2026-12-06)

Every decision saved on the review page goes back into the pipeline (`reviewed.py` reads and checks them; a decision
whose clip is gone, whose category changed or whose gloss is not in the category is not used and is listed).

| Where | What the decision does |
|---|---|
| `align_v2.py` | a reviewed gloss is a fixed point of its take (the clips around it are aligned relative to it) and a fixed reference for the other signers in every round; junk / several signs / split are anchored as junk and are never references |
| `finalize_v2.py` | the reviewed gloss is the final label (`reviewed`); `unsure` clips are never auto / keep; unsafe decisions go back to review (`review_flag`: out_of_order, retake_conflict, not_honoured); an undecided clip that your decisions moved, with margin < 0.5, goes to review (`moved`) |
| `label_extra.py` | reviewed named clips are references; a reviewed piece is fixed in its take's alignment; its label is final |
| `split_long.py`, `build_review.py`, `spotcheck_extra.py`, `raw_place.py` | `reviewed` counts as a confirmed label (reference clip) |
| `review_queue.py`, `build_review.py` | decided clips stay on the page; flagged ones are priority 1 with a reason |

After a review session, click **Exit…** on the review page (see `review/README.md`): it runs `after_review.py` with a
progress bar and shows the check. On the command line, one command runs the whole chain and the check (`after_review.py`, ~7 min; log in
`work/after_review.log`). It waits while a `pipeline/raw_*` job is running, backs up the outputs, and puts the old
outputs back if any step or the check fails:

```bash
~/miniconda3/envs/video_trim_gpu/bin/python ~/tsl-one-s-v2/pipeline/after_review.py
```

Automatic: `after_review.py --watch` keeps running and does the same by itself whenever there are new decisions and
none has been saved for 15 minutes (`--idle`), so the page is not rebuilt in the middle of a session.

The steps it runs: `align_v2.py ... --skip 0.2 --prior 0.1` → `finalize_v2.py` → `review_queue.py` →
`label_extra.py` → `../review/build_review.py` → `check_decisions.py` (exit 1 = FAIL; `--accept` saves a new baseline).

`check_decisions.py` (your decisions as known answers): A. every decision is applied (or sent back with a reason),
every decided clip is on the page; B. held-out test: your answers are hidden in 5 fixed groups (a retake group
together) and the aligner must find them using your other decisions; C. regression: FAIL if an answer that was found
before is now wrong, or a wrong answer would now get through without review. Run it after any change to the
aligner, finalize or their settings (with `selftest_shift.py`).

First result (146 decisions, 97 usable as held-out answers, 2026-12-06):

| | correct | correct and margin >= 0.5 (no review needed) | wrong and not reviewed |
|---|---|---|---|
| without your decisions | 93 | 2 | 0 |
| with your other decisions | 90 | 17 | 0 |

So the decisions make the aligner much more certain near them (more clips need no review), and no wrong label got
through unreviewed.

## Cutting from the original recordings (2026-12-06)

Design and failure-mode table: `../RAW_PIPELINE_SAFETY.md`. Every original is keyed by its path under the raw root
(`rid`), never by its file name (328 names repeat inside one school). Shared guards: `raw_common.py` (read-only mount,
free space on C:, the original unchanged since it was probed).

One school, all steps, stopping at the first failure:

```bash
cd ~/tsl-one-s-v2 && ~/miniconda3/envs/video_trim_gpu/bin/python pipeline/raw_school.py 13.01.2025_Sot_Chon_720p
```

| Step | Script | Output |
|---|---|---|
| 0 inventory, duplicates, header checks (all schools) | `raw_probe.py` | `work/raw/ledger.csv`, `probe_issues.csv` |
| 1 speech recognition | `raw_asr.py` | `work/raw_asr/<rid>.json`, `work/raw_audio/<rid>.wav` |
| 1b words → glosses, wrong-folder and similar-word checks | `raw_words.py` | `work/raw/words/<school>.csv`, `_files.csv` |
| 2 pose of the originals | `raw_pose.py` | `pose_orig/<rid>.npz` + `.json` (frame-count check) |
| 3 existing clips located in the originals | `raw_place.py` | `work/raw/place/<school>.csv` |
| 4 signer of each file (placed clips + camera; author confirms) | `raw_signer.py` | `work/raw/signer/<school>.csv` |
| 5 one cut per announcement, cut checks, retakes | `raw_slots.py` | `work/raw/slots/<school>.csv`, `_orphans.csv` |
| 5b cameras recorded at the same moment (second microphone) | `raw_sync.py` | `work/raw/sync/<school>.csv` |
| gate: spoken word vs known labels | `raw_gate.py` | `work/raw/gate/<school>.json` |
| 6 verdict: keep / new / review | `raw_verdict.py` | `work/raw/verdict/<school>.csv`, `_missing.csv` |
| alarm test (injected faults) | `raw_selftest.py` | `work/raw/selftest/<school>.json` |
| review items | `raw_review_build.py` | `work/raw/review_items.json` → page `/originals` |
| after review: re-check, final table | `raw_validate.py` | `work/raw/final/<school>.csv`, `work/raw/check/` |
