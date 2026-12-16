# V2 label review tool

A local web page for going through the review queue (6,325 clips after the retake change of 2026-12-06). It runs only on this PC: the server listens on
127.0.0.1 and nothing is uploaded. The Desktop-copy videos are only read, never changed.

## Start

Double-click **TSL review** on the Windows Desktop. It starts the tool in a minimized window and opens the page in
your browser (if the tool is already running, it only opens the page). Finish with **Exit…** in the page: after
**Close the review tool** the window closes by itself. Shortcut: `TSL review.lnk` on the Desktop →
`wsl.exe -d Ubuntu-20.04 -- bash ~/tsl-one-s-v2/review/start.sh` (icon in `%LOCALAPPDATA%\TSLReview`).

By hand:

```bash
cd ~/tsl-one-s-v2 && ~/miniconda3/envs/video_trim_gpu/bin/python review/serve.py
```

Then open http://localhost:8765 in a browser on this PC (works from Windows). Stop the server with Ctrl+C.

## What is running? (Jobs)

- **Jobs** on the Windows Desktop opens a window that shows, every 5 s, what runs on this computer for every
  project: whether WSL restarted (that stops every job), free memory, GPU use, every running program with its time,
  CPU, memory and GPU use, the progress of the matcher training, the after-review update and the checks, and every
  job started in the background in the last 2 days (running / finished / failed / died). Closing it stops nothing.
- The same view is the **Jobs** link at the top of the review page (http://localhost:8765/jobs).
- It is the shared tool `~/tools/jobwatch` (README there); this project's progress lines are in `.jobwatch.py`.
- Long jobs are started with `pipeline/jobrun.py NAME --what "..." -- CMD` so that they appear there.

## Use

- Type your name in **Reviewer** first. Each decision is saved under that name.
- Top row: the clip to label (middle), with the clips recorded just before and after it and their current labels.
- Bottom row: up to 5 candidate glosses (the aligner's proposal, the file-name gloss, and the best matches), each
  shown by the closest clip of that gloss from another signer.
- Keys: `1`–`5` choose a candidate, `M` several signs / bad cut, `J` not a sign / junk, `U` unsure, `R` (first take of a
  retake only) wrong sign, replaced by its retake, `A` accept the aligner's proposals for the
  whole shifted run (asks first and lists every clip; long clips in the run are left out and must be split), `→` skip, `←` back,
  `Space` replay all videos. Keys go by the physical key, so they work with the Thai keyboard layout and Caps Lock.
- "Other gloss in this category…" lets you pick any gloss in the category.
- Filters: priority, source (named clips, unnamed pieces, 9999 placeholders, Need processing), category, signer,
  and whether to show only clips that have no decision yet. The filters are remembered in the browser.

Long clips: the frame count is shown for every clip, with a red warning when the clip is more than 3x the
category median and over 250 frames (all 387 long clips are in the queue; the **Length** filter shows only these).
Many of them contain several signs because the cutter missed the pauses between signs.

### Retakes

When the signer made the wrong sign, the sign was recorded again as a single clip (a separate short camera file in
the originals). A retake you have already looked at is named `SS_CC_GGGG_n` next to its first take `SS_CC_GGGG`;
one you have not looked at has an ordinary name (often the next number by position), and is found from the
originals: a file with one announced word whose first take is in an earlier file of the same camera
(`pipeline/retakes.py` → `work/v2_retakes.csv`).

- A retake is **not a slot of its own**: the aligner ties it to its first take, scores the slot with the retake (the
  first take was the wrong sign), and gives every clip of the group the slot's gloss. Before this, the retake took
  the next slot and shifted every later clip by one.
- The first take gets the decision `retaken` (no label). The retake keeps its file-name gloss when the aligner agrees,
  like any clip. If the slot's gloss differs from the file name and the matcher does not rank it in its top 3 for the
  retake, it goes to review (priority 1, "retake: the matcher does not confirm…").
- On the page a **Retake group** box shows the first take (red) and the retake(s) (green = the one used) with their
  labels. Every take in the box must have been watched (70%) before deciding. Choosing a gloss for a retake also
  saves `retaken` for its first take. For a first take, `R` marks it as replaced; giving it a gloss asks first, and
  warns if its retake already has that gloss. The server accepts `retaken` only for a first take.
- Retakes are never part of an accept-all run (`A`).
- After review: `python pipeline/validate_retakes.py` (→ `work/retake_check.csv`) lists groups where the first take
  and the retake got different glosses, the wrong sign is kept next to its retake, a slot is left empty, a retake's
  gloss is used by another clip of the signer, or V1 published the first take.

### Trim panel (long clips)

For a long clip the page shows a **Trim panel** instead of the whole-clip candidates. `pipeline/split_long.py`
has proposed where each sign starts and ends (cuts only where the hands are back at rest) and which gloss each
piece is. In the panel:

- The timeline shows how high the hands are (grey), the pieces (coloured bands) and the playhead. Drag a band's
  edge to move a cut; click to jump. `,` `.` step one frame, `[` `]` set the selected piece's in / out point to the
  playhead, `S` split at the playhead, "Merge with next", "Add piece here", `Del` delete.
- `Space` plays the selected piece in a loop, `P` plays all pieces in turn, `↑` `↓` select a piece.
- Each piece has its own candidates (`1`–`8`) with a reference clip by another signer, or `X` junk (false start,
  retake). "All glosses of this category" is in the same list.
- `Enter` saves. The split is written to `splits.csv` and `decisions.csv` gets `split`.
- If the clip cannot be split here (e.g. signs run into each other with no rest), press `M`: it is re-cut later
  from the original recording (Trim mode from the originals).

Safeguards (each one is there because something could otherwise go wrong unnoticed):

| Risk | Safeguard |
|---|---|
| Labels by position : one skipped gloss shifts every later label | A gloss is pre-selected only if the number of pieces equals the number of glosses the aligner expects here, the matcher ranks it top 3 for that piece, and no sequence shifted by ±1 or ±2 fits better. Otherwise nothing is pre-selected and every piece must be chosen by eye. The self-test checks that a shifted sequence is not pre-selected. |
| A cut inside a sign | Cuts only where the hands rest for ≥ 5 frames. A cut made at a half-way dip is marked. A sign moving at the first or last frame is marked "may be cut off". |
| Two signs left in one piece, or one sign split in two | Pieces much longer or shorter than the category median are marked; the count is compared with the aligner's. |
| Wrong gloss chosen | Every piece shows the reference clip of its label; a gloss the signer already has, a gloss chosen twice, or one not expected here is marked. `validate_splits.py` re-runs the matcher on the saved frames. |
| Saving without looking | A piece must have been played (70% of its frames) before the split can be saved; the save dialog lists every open warning. |
| Frame numbers that do not match the video | The proposal is blocked if the video's frame count differs from the pose file; the Trim video is checked (same frame count, starts at 0) before use. |
| The source video or the proposals change after review | The source's size and time are stored and checked when saving and in `validate_splits.py`; a page opened before the proposals were rebuilt is refused. |
| An old page left open after the tool is updated | The page is never cached; every save carries the page version and an old page is refused with a reload banner. |
| A long clip forgotten | `build_review.py` stops with an error if any long clip is missing from the queue; `validate_splits.py` lists undecided long clips. |
| Accept-run labelling a long clip as one sign | `A` leaves long clips out of the run. |
| A retake taking a slot of its own (shifts every later label) | Retakes are tied to their first take in the aligner; found by name and, independently, from the originals; the two must agree (else `conflict` → review). |
| A wrong first take kept as a second clip, or first take and retake labelled differently | The page asks before either; `validate_retakes.py` lists any that got through. |

How well the splitter works is measured by its self-test (`work/split_selftest.json`, shown at the top of the
panel): the splitter is run on joined runs of 2–5 consecutive clips whose labels are confirmed, so the right answer is
known.

Decision 2026-12-06: pre-selection uses the matcher's top 3, not only #1. Self-test: 1,763 pre-selected labels right
and 0 wrong. When the self-test was given a sequence shifted by one gloss, 30 of 6,488 pieces were still pre-selected
(all wrong). Top 3 was kept so that more pieces stay pre-selected; watching each piece and `validate_splits.py` are
what catch those cases.

After a review session: `python pipeline/validate_splits.py` (writes `work/split_check.csv`).

Suggested order: priority 1 named clips by category, using **A** on runs (1,007 runs cover 3,477 clips), then
unnamed pieces, then priorities 2 and 3.

## Files

| File | What |
|---|---|
| `../pipeline/split_long.py` | split proposals for long clips → `work/split_proposals.json`, self-test → `work/split_selftest.json` (~15 min; re-run keeps proposals whose source is unchanged) |
| `../pipeline/validate_splits.py` | checks the saved splits → `work/split_check.csv` |
| `../pipeline/retakes.py` | finds retakes → `work/v2_retakes.csv` (run before `align_v2.py`) |
| `../pipeline/review_queue.py` | the review queue → `work/v2_review_queue.csv` (was an inline step) |
| `../pipeline/validate_retakes.py` | checks the retake groups after review → `work/retake_check.csv` |
| `build_review.py` | builds `items.json` from `work/v2_review_queue.csv`, `work/v2_extra_labels.csv` and the distance files (~15 s). Re-run after re-running the relabeller. |
| `serve.py` | the local server |
| `index.html` | the page |
| `splits.csv` | the saved splits of long clips (time, reviewer, clip, cat, n_frames, source signature, proposal time, pieces as JSON: start, end, gid, how). The latest row per clip counts. |
| `decisions.csv` | the decisions (appended; time, reviewer, clip, cat, choice, note, via). The latest row for a clip counts. Choice is a gloss ID, `multi` (several signs / bad cut: re-cut from the original), `split` (see `splits.csv`), `junk`, `unsure` or `retaken` (first take replaced by its retake; via `retake`). |
| `cache/` | 360p H.264 previews made on first view (browsers cannot play the MPEG-4 Part 2 originals); safe to delete |

### What happens to your decisions (2026-12-06)

Your decisions are used by the pipeline the next time it runs: click **Exit…** (top right) when you stop reviewing (`pipeline/README.md`, "Learning from your decisions"):
a gloss you choose becomes the clip's final label (`decision = reviewed` in `work/v2_labels.csv`), a fixed point
for the aligner in that take, and a reference clip for every other signer. A clip you marked `unsure` is never
labelled automatically. Decisions that cannot be applied safely come back to the queue at priority 1 with a reason:

| Reason on the page | What to do |
|---|---|
| your label is out of recording order with your other labels in this take | check it; choose the same label again to confirm it |
| you gave the first take and its retake different glosses | check both takes (the first take is usually the wrong sign) |
| your label could not be placed in the take | check it |
| your decisions on nearby clips changed this label, but the margin is low | an undecided clip: choose its gloss |

Decided clips always stay on the page (turn off "only undecided" to see them), so any decision can be changed.

### Exit… (put your decisions into the labels, check them, close the tool)

1. **Exit…** shows how many clips you decided since the last successful update and how long the update takes
   (measured on this computer). Choose **Update and check**, **Close without updating** (your decisions are saved and
   used next time), or **Back to reviewing**.
2. A progress bar with the time left and every step (re-align with your decisions → final labels → queue → unnamed
   pieces → page → held-out check). Saving is paused while it runs. If a cutting-from-originals job is running, it
   waits for it first (that job reads the label table). The update is a separate process: closing the page, the tool
   or the browser does not stop it, and the panel comes back when you open the page again.
3. The result: passed / failed, your hidden answers found without and with your decisions, decisions sent back to
   you, and anything that got worse. **Close the review tool** stops the server (frees memory).

If anything fails (a step, or the check), the labels from before are put back and the new ones are kept for a look.
If the computer or WSL is closed in the middle of an update, the next start of the tool puts the labels from before
back and the panel says so. Command-line equivalent: `pipeline/after_review.py` (also `--watch`).

## Originals page (cuts from the original recordings)

`http://localhost:8765/originals` (same server). Items come from `pipeline/raw_review_build.py`
(`work/raw/review_items.json`); decisions go to `review/raw_decisions.csv`, signer confirmations to
`work/raw/signer_decisions.csv`. See `../RAW_PIPELINE_SAFETY.md`.

- **Signs** view: the window of the original around one announcement, **with sound**. Timeline: words heard (blue),
  hand height (grey line), the proposed cut (green, drag its edges), other movements (orange). Candidates: the spoken
  word, the existing clip's label, the other camera's word and the matcher's top glosses, each with a reference clip
  of another signer.
- Keys: `A` play from the announcement, `Space` play the cut, `,` `.` one frame, `[` `]` in / out at the playhead,
  `1`–`8` candidate, `J` not a sign, `M` several signs, `U` unsure, `W` wrong sign (first take of a retake),
  `N` not this signer, `Enter` save, `→` skip, `←` back.
- Save stays off until you have played the announcement with sound on (`A`) and watched 70% of the cut.
- Some items are hidden known answers and some are a random audit of the automatic decisions; they look like any
  other item. `pipeline/raw_validate.py` reports how many known answers were matched.
- **Signers of files** view: thumbnails of each group of originals (same camera and day) with the proposed signer;
  type the signer (two digits, or `none`) and confirm. Then re-run `raw_signer.py` and `raw_verdict.py`.
- The preview is cut by frame number and checked (frame count); a preview that fails the check is refused.
