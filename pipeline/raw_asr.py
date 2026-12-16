"""Step 1: transcribe original recordings (read-only on /mnt/g) and keep only small outputs.

usage: raw_asr.py --school SCHOOL [--cats 25,08] [--redo]
       raw_asr.py SCHOOL CATEGORY_FOLDER [...]          (old form, still accepted)
Files come from the ledger (work/raw/ledger.csv, use = 1), so excluded folders and duplicate copies are never
transcribed. Files at the school root (no category) are included when --cats is not given.
For each video: check that the original is unchanged since the probe, extract a 16 kHz mono audio track to
work/raw_audio/<rid>.wav (for the review page; ~2 MB per minute), transcribe it with faster-whisper (Thai, local
GPU) and detect voice segments. Output work/raw_asr/<rid>.json:
  rid, file, path, src (E: camera original or G: copy), size, mtime, qhash (the source as probed), duration, fps,
  n_frames, has_audio, asr_version, model, params, av_offset, speech: [[start, end]], tokens: [{text, start, end, chars, flags}]
All times are on the VIDEO clock (seconds from the first video frame): the audio track's times are shifted by
av_offset = audio start - video start (AVCHD .MTS files: e.g. video 1.100 s, audio 1.033 s -> -0.067 s, 2 frames).
Token flags (the matcher never uses a flagged token as a label source):
  outside_speech   its end is not inside any voice segment (Whisper invents text on silence)
  repeat           the same text 3+ times in a row (a Whisper loop)
  hallucination    a phrase Whisper is known to invent (credits, 'thanks for watching', ...)
Files done with the current ASR_VERSION and an unchanged source are skipped.
Run with the 'whisper' conda env and LD_LIBRARY_PATH set to its nvidia/cublas and nvidia/cudnn lib folders.
"""
import argparse, json, os, re, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import raw_common as rc

H = rc.H
MODEL = 'deepdml/faster-whisper-large-v3-turbo-ct2'
ASR_VERSION = 2          # 2: times on the video clock (sound/picture start offset applied)
PARAMS = dict(language='th', vad_filter=True, vad_parameters=dict(min_silence_duration_ms=500), word_timestamps=True,
              condition_on_previous_text=False, beam_size=5, temperature=0.0)
SPEECH = dict(min_silence_duration_ms=300, speech_pad_ms=100)
HALLU = re.compile(r'(ขอบคุณที่รับชม|ซับไตเติ้ล|subtitle|subscribe|ติดตามช่อง|กดไลค์|amara|โปรดติดตาม)', re.I)


def av_offset(path):
    """audio start - video start (s). Word times are measured on the audio track (t = 0 at its first sample);
    a frame index counts from the first video frame. time on the video clock = audio time + av_offset."""
    o = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=codec_type,start_time', '-of', 'json', path],
                       capture_output=True, text=True)
    st = {}
    for s in json.loads(o.stdout or '{}').get('streams', []):
        st.setdefault(s.get('codec_type'), float(s.get('start_time') or 0))
    return round(st.get('audio', 0.0) - st.get('video', 0.0), 4) if 'audio' in st and 'video' in st else 0.0


def shift(rec, av):
    for s in rec['speech']:
        s[0] = round(s[0] + av, 3); s[1] = round(s[1] + av, 3)
    for t in rec['tokens']:
        t['start'] = round(t['start'] + av, 3); t['end'] = round(t['end'] + av, 3)
        t['chars'] = [[round(a + av, 3), round(b + av, 3)] for a, b in t['chars']]


def out_path(rid):
    return f'{H}/work/raw_asr/{rid}.json'


def wav_path(rid):
    return f'{H}/work/raw_audio/{rid}.wav'


def tokens(segs, speech):
    """space-separated words with times. Whisper's per-letter times for Thai often put the first letters of a word
    seconds too early, but the end of a word is reliable. Each word therefore starts at the start of the speech
    segment (voice activity, 'speech' in seconds) that contains its end, and never before the previous word's end.
    The letter times are kept ('chars') for checking."""
    out = []
    prev_end = 0.0
    for s in segs:
        pieces = [(ch, w.start, w.end) for w in (s.words or []) for ch in w.word.strip()]
        k = 0
        for t in s.text.split():
            chars = pieces[k:k + len(t)]; k += len(t)
            if not chars:
                continue
            end = chars[-1][2]
            seg = [a for a in speech if a[0] - 0.1 <= end <= a[1] + 0.3]
            st = seg[0][0] if seg else chars[-1][1]
            st = max(st, prev_end)
            flags = [] if seg else ['outside_speech']
            if HALLU.search(t):
                flags.append('hallucination')
            out.append(dict(text=t, start=round(st, 2), end=round(end, 2),
                            chars=[[round(c[1], 2), round(c[2], 2)] for c in chars], flags=flags))
            prev_end = end
    for i in range(len(out)):                       # 3+ identical tokens in a row: a Whisper loop
        run = [j for j in range(max(0, i - 2), min(len(out), i + 3)) if out[j]['text'] == out[i]['text']]
        if len(run) >= 3 and all(b - a == 1 for a, b in zip(run, run[1:])):
            out[i]['flags'].append('repeat')
    return out


def done(rid, led):
    p = out_path(rid)
    if not os.path.exists(p):
        return False
    try:
        d = json.load(open(p, encoding='utf-8'))
    except Exception:
        return False
    return (d.get('asr_version') == ASR_VERSION and str(d.get('size')) == led['size']
            and str(d.get('mtime')) == led['mtime'] and d.get('model') == MODEL)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('pos', nargs='*'); ap.add_argument('--school'); ap.add_argument('--cats', default='')
    ap.add_argument('--redo', action='store_true')
    a = ap.parse_args()
    if a.pos:                                        # old form: SCHOOL FOLDER [...]
        a.school = a.pos[0]; a.cats = ','.join(rc.cat_id(f) for f in a.pos[1:])
    rc.guard_readonly(); rc.guard_space()
    L = rc.load_ledger()
    cats = [c.zfill(2) for c in a.cats.split(',') if c]
    todo = [r for r in L.values() if r['school'] == a.school and r['use'] == '1' and (not cats or r['cat'] in cats)]
    todo = [r for r in todo if a.redo or not done(r['rid'], r)]
    rc.log(f'{a.school}: {len(todo)} files to transcribe')
    from faster_whisper import WhisperModel
    from faster_whisper.audio import decode_audio
    from faster_whisper.vad import get_speech_timestamps, VadOptions
    m = WhisperModel(MODEL, device='cuda', compute_type='int8_float16')
    for i, led in enumerate(sorted(todo, key=lambda r: r['rid']), 1):
        rid = led['rid']
        rc.check_source(rid, L)
        if i % 20 == 0:
            rc.guard_space()
        path = rc.path_of(rid)
        rec = dict(rid=rid, file=led['file'], path=path, src=led.get('src', 'G'), size=int(led['size']), mtime=int(led['mtime']), qhash=led['qhash'],
                   duration=float(led['duration'] or 0), fps=float(led['fps'] or 0), n_frames=int(led['nb_frames'] or 0),
                   has_audio=led['has_audio'] == '1', asr_version=ASR_VERSION, model=MODEL,
                   params={k: v for k, v in PARAMS.items()}, speech=[], tokens=[])
        if rec['has_audio']:
            wav = wav_path(rid); os.makedirs(os.path.dirname(wav), exist_ok=True)
            tmpw = f'{wav}.{os.getpid()}.tmp.wav'      # per process: two runs on one file must not share a temp file
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', path, '-vn', '-ac', '1', '-ar', '16000', tmpw], check=True)
            os.replace(tmpw, wav)
            audio = decode_audio(wav, sampling_rate=16000)   # read back the file the matcher will use
            if abs(len(audio) / 16000 - rec['duration']) > 1.0:      # a broken read gives a short track
                raise SystemExit(f'STOP: audio of {rid} is {len(audio) / 16000:.1f} s, the file {rec["duration"]:.1f} s')
            segs, _ = m.transcribe(wav, **PARAMS)
            speech = [(s['start'] / 16000, s['end'] / 16000) for s in
                      get_speech_timestamps(audio, VadOptions(**SPEECH))]
            rec['speech'] = [[round(x, 2), round(y, 2)] for x, y in speech]
            rec['tokens'] = tokens(list(segs), speech)
            rec['av_offset'] = av_offset(path)
            shift(rec, rec['av_offset'])           # every time from here on is on the video clock
        out = out_path(rid); os.makedirs(os.path.dirname(out), exist_ok=True)
        tmpj = f'{out}.{os.getpid()}.tmp'
        json.dump(rec, open(tmpj, 'w', encoding='utf-8'), ensure_ascii=False)
        os.replace(tmpj, out)
        rc.log(f'[{i}/{len(todo)}] {rid}: {rec["duration"]:.0f}s, {len(rec["tokens"])} words: '
               + ' '.join(t['text'] for t in rec['tokens'])[:120])
    rc.log('done')
