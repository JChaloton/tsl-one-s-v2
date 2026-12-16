# TSL-ONE-S V2

Tools and checks for preparing version 2 of **TSL-ONE-S**, a Thai Sign Language (TSL) word-level video dataset.
V2 re-cuts and re-labels the whole recorded set from the original recordings, so that every clip can be traced to its
source and to the reason it got its label.

> **Status: work in progress, not a dataset release.** This repository holds code, documents and the
> gloss list. It holds **no videos, pose files, label tables or trained models**. See [Data and privacy](#data-and-privacy).

## Contents

- [Goal](#goal)
- [How it works in brief](#how-it-works-in-brief)
- [The dataset in numbers](#the-dataset-in-numbers)
- [How a sign gets its label](#how-a-sign-gets-its-label)
- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Usage](#usage)
- [Checks](#checks)
- [The learned matcher](#the-learned-matcher)
- [Current state](#current-state)
- [Data and privacy](#data-and-privacy)
- [License](#license)
- [Glossary of terms](#glossary-of-terms)

## Goal

Version 1 (4,152 clips, 184 glosses, 29 signers) was published with a paper in IEEE Access. Version 2 aims to cover
everything that was recorded: about 30,000 signs across almost 2,000 glosses.

At that size, labels cannot simply be numbered by their position in a recording. If one sign is skipped, repeated or
merged with its neighbour, every later clip would get the wrong label. So in this pipeline **no label is ever assigned
from position alone**, and every automatic step has a check that is tested.

## How it works in brief

In the recordings, each word is said aloud before it is signed. The sound tells which word it is, and the hand movement
gives a separate check.

1. **Listen.** Whisper, a ready-made speech model, finds each spoken word and matches it to the Thai gloss list.
2. **Track.** MediaPipe, a ready-made pose model, turns every video frame into hand and body points.
3. **Cut.** The sign after each spoken word becomes one clip, cut where the hands are at rest.
4. **Compare.** A small neural network trained in this project turns each sign into a "fingerprint" of 256 numbers and
   compares it with other signers' clips. On signers it had not seen, the right gloss came first 90% of the time,
   choosing within one category.
5. **Decide.** A label is accepted automatically only when independent sources agree. Everything else goes to a person.
6. **Learn.** The reviewer's answers become trusted examples, and the network is retrained. A new version is used only
   if it passes every test.

Clips that were already cut have no sound. An aligner labels them from how each sign looks and the known word order.

## The dataset in numbers

| | Version 1 | Version 2 (being prepared) |
|---|---|---|
| Clips | 4,152 | about 30,000 signs recorded; 32,818 processed clips indexed so far |
| Glosses | 184 | 1,986 in the prompt list |
| Categories | 8 | 50 |
| Signers | 29 | 29 |
| Original recordings | not linked | 7,509 video files, about 222 GB |

The recordings were made at schools for the deaf across Thailand. The 50 categories are listed in
[`pipeline/categories.txt`](pipeline/categories.txt) and the prompt list is
[`TSL_ONE_Glossary.xlsx`](TSL_ONE_Glossary.xlsx) (row number = gloss ID).

Clip names follow `SS_CC_GGGG`: signer, category, gloss. For example, `01_25_0917` is signer 01, category 25 (Sports),
gloss 0917. A suffix such as `_1` marks another take.

## How a sign gets its label

In the original recordings each word is **announced aloud** before it is signed. That gives a source of truth that does
not depend on the order of the clips.

| Source | What it uses | Role |
|---|---|---|
| A. Spoken word | Whisper speech recognition on the camera's sound | main source for cuts from the originals |
| B. Second microphone | the same announcement recorded by another camera | independent confirmation of A |
| C. Pose matcher | the sign compared with other signers' confirmed clips | veto only, never the confirming source |
| D. Existing clip | a processed clip located at the same place in the original | keeps a confirmed clip and its label |
| E. The author | the review page, with video and sound | final decision |

Three rules apply everywhere:

1. **Two independent sources** must agree before a label is accepted automatically.
2. **Every automatic step has a check**, and every check is tested by injecting the fault it should catch.
3. **Fail closed.** If a check cannot run, the item goes to review or the run stops.

There are two routes into the dataset:

```text
Processed clips                              Original recordings
  extract_v2.py      pose of every clip        raw_probe.py    inventory and duplicates
  match_v2.py        cross-signer screening    raw_asr.py      speech recognition
  pairwise_v2.py     clip-to-clip distances    raw_words.py    words to glosses
  retakes.py         find retakes              raw_pose.py     pose of the originals
  align_v2.py        align takes to glosses    raw_place.py    locate existing clips
  finalize_v2.py     one label per clip        raw_signer.py   who is in each file
  label_extra.py     unnamed segments          raw_slots.py    one cut per announcement
         |                                     raw_sync.py     pair cameras
         |                                     raw_gate.py     known-answer gate
         |                                     raw_verdict.py  keep / new / review
         |                                              |
         +-----------------> review/ <------------------+
                                |
                  after_review.py, raw_validate.py
                                |
                  manifest/ (one SQLite file)
```

The full design, with a table of failure modes and safeguards, is in
[`RAW_PIPELINE_SAFETY.md`](RAW_PIPELINE_SAFETY.md).

## Repository layout

| Path | What it holds |
|---|---|
| [`pipeline/`](pipeline/README.md) | all processing, labelling, matching and checking scripts |
| [`review/`](review/README.md) | the local review web page |
| `manifest/` | schema, builder and checks for the SQLite manifest, the single table of the dataset |
| [`env/`](env/README.md) | pinned conda environments |
| [`RAW_PIPELINE_SAFETY.md`](RAW_PIPELINE_SAFETY.md) | safety design: failure modes, safeguards and alarm tests |
| [`TSL_ONE_Glossary.xlsx`](TSL_ONE_Glossary.xlsx) | the Thai prompt list; the row number is the gloss ID |

Scripts also read and write folders that exist only on the working computer, such as `desktop_copy/`, `pose_v2/`,
`pose_orig/`, `audit_v2/`, `release/`, `private/` and `work/`.

## Setup

The pipeline runs on one machine: Ubuntu under WSL2, 7.6 GB RAM and an NVIDIA RTX 3050 Laptop GPU. The scripts expect
the project at `~/tsl-one-s-v2` and Miniconda at `~/miniconda3`.

```bash
git clone https://github.com/JChaloton/tsl-one-s-v2.git ~/tsl-one-s-v2
cd ~/tsl-one-s-v2
conda env create -f env/video_trim_gpu.yml
conda env create -f env/whisper.yml
conda env create -f env/spoter_python310.yml
```

| Environment | Python | Used for |
|---|---|---|
| `video_trim_gpu` | 3.9 | the pipeline, the review page, MediaPipe pose |
| `whisper` | 3.11 | speech recognition (faster-whisper, `large-v3-turbo`) |
| `spoter_python310` | 3.10 | training the learned matcher (PyTorch, GPU) |

You also need `ffmpeg`. If conda cannot solve an environment, use the matching `env/*.pip.txt`. Pose, transcripts and
labels depend on these versions, so do not upgrade them casually.

**The code cannot run end to end from a clone alone.** It needs data that is not in this repository:

- the processed clips in `desktop_copy/`
- the original recordings on Google Drive, mounted **read-only** at `/mnt/g` (scripts refuse a writable mount)
- label tables from earlier steps, and the V1 release files used as known answers

Use it as a worked example of the method, or adapt it to your own recordings.

## Usage

Run commands from `~/tsl-one-s-v2`. The examples use this shortcut:

```bash
PY=~/miniconda3/envs/video_trim_gpu/bin/python
```

**Review labels.** Start the page, then open <http://localhost:8765>. It listens on this computer only and uploads
nothing.

```bash
$PY review/serve.py
```

**Apply the decisions.** The **Exit…** button does this. It takes a git snapshot of the project folder, rebuilds the labels, checks them, and
restores the previous outputs if anything fails. By hand:

```bash
$PY pipeline/after_review.py
```

**Process one school from the originals.** This runs every step in order and stops at the first failure:

```bash
$PY pipeline/raw_school.py 13.01.2025_Sot_Chon_720p
```

**Run long jobs in the background.** `jobrun.py` wraps `jobwatch`, a separate local tool that is not in this repository:

```bash
$PY pipeline/jobrun.py my_job --what "what it does" -- pipeline/raw_school.py 13.01.2025_Sot_Chon_720p
```

Do not run matcher training or the full checks while a `raw_*.py` job is running: memory is limited.

Each script explains its options in the comment at the top of the file. Step-by-step instructions are in
[`pipeline/README.md`](pipeline/README.md) and [`review/README.md`](review/README.md).

## Checks

Run the quick checks after any change (about 1 minute):

```bash
$PY pipeline/check_all.py
```

`--full` adds the slow known-answer tests.

| Check | What it proves |
|---|---|
| `manifest/check_v2_manifest.py` | the manifest is current and consistent |
| `pipeline/check_decisions.py` | every review decision is applied, and no known answer got worse |
| `pipeline/selftest_shift.py` | the aligner recovers when labels are shifted by position |
| `pipeline/raw_selftest.py` | every injected fault in a school is caught |
| `pipeline/raw_gate.py` | the spoken words agree with known labels before a school may accept anything automatically |
| `pipeline/spoken_confirm.py --selftest` | unsafe automatic acceptances are refused |
| `pipeline/validate_*.py` | labels, splits and retakes agree with known answers |

A school passes the gate at 95% label agreement and 90% of cuts overlapping well. Until then, everything from that
school goes to review. Where automatic acceptance is allowed, a random 3% still goes to the reviewer as a blind audit.

## The learned matcher

The pose matcher compares a sign with confirmed clips from other signers. The first version used dynamic time warping
(DTW). A learned model replaced it as source C on 8 December 2026, after passing every gate.

### How it works

1. **Input.** MediaPipe Holistic gives body and hand points for every frame. Each frame becomes 88 numbers: the position
   of both hands and the shape of both hands. Positions are centred on the shoulders and scaled by shoulder width, so
   body size and camera distance matter less. The active part of the clip is resampled to 40 time steps.
2. **Network.** A small temporal convolution network turns the 40 x 88 input into a "fingerprint" of 256 numbers. It has
   one input layer, four residual blocks with dilation 1, 2, 4 and 8 (192 channels), then attention pooling and max
   pooling over time.
3. **Training.** The network learns to classify all glosses with a cosine classifier and a margin. Clips of the same gloss
   get close fingerprints, whoever the signer is. During training, clips are randomly mirrored, trimmed, scaled and
   given a little noise. The optimiser is AdamW, for 60 epochs.
4. **Matching.** A clip is compared with clips of the same category from *other* signers by cosine distance. Its mirrored
   version is compared too, for left-handed signers. The score of a gloss is the mean distance of its three nearest clips.

The model in use was trained on 25,993 clips covering 1,985 glosses. Those labels come from review, version 1 and the
aligner. Labels accepted because of the spoken word are never used for training, so the sound and the matcher stay
independent. The pipeline runs the trained network in plain NumPy and does not need PyTorch.

The speech, pose and face models (Whisper, MediaPipe and InsightFace) are used as published, with no training here.

### Results

| On signers not seen in training (n = 3,383) | Top-1 | Top-3 |
|---|---|---|
| DTW | 60.0% | 77.9% |
| Learned matcher | 90.2% | 97.3% |

These figures come from 5-fold cross-validation over signer groups, scored against confirmed labels only. The
matcher chooses only among the glosses of one category, so this is **not** a benchmark of open sign recognition.

### Retraining

The matcher retrains itself, but a new model is used only if it beats DTW, hurts no signer group, is not worse than the
current model, passes a shuffled-label test and passes the full checks. The aligner stays on DTW so that the two remain
independent.

## Current state

As of 16 December 2026:

- **Processed clips:** pose is extracted for all of them, and labels are proposed. 5,381 named clips and 906 unnamed
  segments wait for review.
- **Chonburi** is the first school processed from the originals. Its alarm tests pass (13 of 13). It has **not** passed
  the gate: label agreement is 92.3% (95% needed), while cut overlap is 93.6% (90% needed). All 6,494 proposed cuts
  therefore go to review.
- **Other schools:** the full route from the originals has not been completed.
- **Not started:** the V2 release itself (rendering, face blurring, final splits).

## Data and privacy

- The recordings show identifiable people. Videos, images, pose arrays, face embeddings and details about signers are
  **not** in this repository and must not be added to it. Please keep them out of issues and pull requests too.
- Original recordings are read-only. No script changes or deletes them.
- The review page runs on the local computer only.

## License

[MIT](LICENSE). It covers the contents of this repository: code, documents and the gloss list. It does **not** cover the
TSL-ONE-S videos or any other dataset files, which are not included here. Third-party tools and models (for example
MediaPipe, Whisper and InsightFace) have their own licenses.

## Glossary of terms

| Term | Meaning |
|---|---|
| Gloss | the written name of a sign, with a four-digit ID |
| Take | one signer's recording of one category |
| Retake | a sign recorded again because the first take was wrong; the first take gets no label |
| Slot | one proposed cut: the sign that follows one announcement |
| Gate | a test with known answers that must pass before anything is accepted automatically |
| Alarm test | a test that injects a fault to prove that a check catches it |
| Originals | the uncut camera recordings |
| Processed clips | the clips cut and cropped by hand or by the version 1 tools |
