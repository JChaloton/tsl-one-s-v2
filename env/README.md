# Environments (pinned 2026-12-07)

Outputs (pose, transcripts, labels) depend on these versions. Rebuild an environment with
`conda env create -f env/<name>.yml`; if conda cannot solve it, create Python of the same version and
`pip install -r env/<name>.pip.txt`.

| env | used for | Python | key packages |
|---|---|---|---|
| `video_trim_gpu` | pipeline/*.py, review tool, pose (MediaPipe Holistic) | 3.9.23 | mediapipe 0.10.21, numpy 1.26.4, opencv 4.11.0.86, scipy 1.13.1 |
| `spoter_python310` | `matcher_train.py` (learned pose matcher training, GPU) | 3.10 | torch 2.7.1+cu126, numpy 1.26.4, scipy 1.10.1 |
| `whisper` | `raw_asr.py` speech recognition | 3.11.18 | faster-whisper 1.2.1, ctranslate2 4.9.2; model `large-v3-turbo`, int8, GPU |

System: ffmpeg 4.2.7 (Ubuntu), NVIDIA RTX 3050 Laptop GPU (driver 596.36), WSL2.

Re-export after installing or upgrading anything:

    conda env export -n video_trim_gpu --no-builds | sed '/^prefix:/d' > env/video_trim_gpu.yml
    ~/miniconda3/envs/video_trim_gpu/bin/pip freeze > env/video_trim_gpu.pip.txt

(and the same for `whisper`). A changed version means pose/ASR outputs made before and after are not directly
comparable; `raw_asr.py` already records the model and parameters in every transcript.
