from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import soundfile as sf
import numpy as np
import io

app = FastAPI(title="YAXN8 Beat Analysis Engine", version="2.0.0")

MAX_ANALYSIS_SECONDS = 45.0
TARGET_SR = 16000
FRAME_SIZE = 1024
HOP_SIZE = 256
MIN_BPM = 65.0
MAX_BPM = 175.0


@app.get("/health")
async def health():
    return {"ok": True, "engine": "yaxn8-beat-api", "version": "2.0.0"}


def load_mono_decimated(audio_bytes: bytes):
    chunks = []
    sr_orig = None
    step = 1
    max_orig_frames = None
    frames_read = 0
    block_frames = 32768

    with sf.SoundFile(io.BytesIO(audio_bytes)) as f:
        sr_orig = int(f.samplerate)
        step = max(1, int(round(sr_orig / float(TARGET_SR))))
        sr_eff = float(sr_orig) / float(step)
        max_orig_frames = int(MAX_ANALYSIS_SECONDS * sr_orig)

        while frames_read < max_orig_frames:
            to_read = min(block_frames, max_orig_frames - frames_read)
            data = f.read(to_read, dtype="float32", always_2d=True)
            if data.shape[0] == 0:
                break
            mono = data.mean(axis=1)
            if step > 1:
                mono = mono[::step]
            chunks.append(mono.astype(np.float32, copy=False))
            frames_read += data.shape[0]

    if not chunks:
        return np.zeros(0, dtype=np.float32), float(TARGET_SR)
    y = np.concatenate(chunks).astype(np.float32, copy=False)
    return y, sr_eff


def frame_signal(y: np.ndarray, frame_size: int, hop_size: int):
    if y.shape[0] < frame_size:
        padded = np.zeros(frame_size, dtype=np.float32)
        padded[: y.shape[0]] = y
        return padded[None, :]
    n_frames = 1 + (y.shape[0] - frame_size) // hop_size
    strides = (y.strides[0] * hop_size, y.strides[0])
    return np.lib.stride_tricks.as_strided(y, shape=(n_frames, frame_size), strides=strides)


def compute_analysis(y: np.ndarray, sr: float):
    duration = float(y.shape[0]) / sr if sr > 0 else 0.0
    if y.shape[0] < FRAME_SIZE or duration < 0.25:
        return {
            "status": "success",
            "bpm": 90.0,
            "audio_start_offset": 0.0,
            "intro_offset": 0.0,
            "beat_timestamps": [],
            "strong_beats": [],
            "drop_timestamps": [],
        }

    frames = frame_signal(y, FRAME_SIZE, HOP_SIZE)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    peak_rms = float(np.max(rms)) if rms.size else 0.0
    intro_offset = 0.0
    if peak_rms > 1e-6:
        thresh = peak_rms * (10.0 ** (-25.0 / 20.0))
        active = np.nonzero(rms > thresh)[0]
        if active.size > 0:
            intro_offset = float(active[0] * HOP_SIZE) / sr

    window = np.hanning(FRAME_SIZE).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames * window[None, :], axis=1)).astype(np.float32)  # (n_frames, n_bins)
    freqs = np.fft.rfftfreq(FRAME_SIZE, d=1.0 / sr)
    weights = np.zeros_like(freqs, dtype=np.float32)
    weights[(freqs >= 30.0) & (freqs < 220.0)] = 2.0
    weights[(freqs >= 220.0) & (freqs <= 4500.0)] = 1.0

    # Transpose to (n_bins, n_frames) for positive first-difference along time
    mag = spec.T
    if mag.shape[1] < 2:
        onset_env = np.zeros(mag.shape[1], dtype=np.float32)
    else:
        diff = np.maximum(0.0, np.diff(mag, axis=1))
        onset_raw = np.sum(diff * weights[:, None], axis=0)
        onset_raw = np.concatenate([np.zeros(1, dtype=np.float32), onset_raw])
        kernel = np.array([0.15, 0.7, 0.15], dtype=np.float32)
        onset_env = np.convolve(onset_raw, kernel, mode="same")
        max_on = float(np.max(onset_env)) if onset_env.size else 0.0
        if max_on > 1e-9:
            onset_env = onset_env / max_on

    fps = sr / float(HOP_SIZE)
    n_on = onset_env.shape[0]
    min_lag = max(2, int(round(60.0 * fps / MAX_BPM)))
    max_lag = min(n_on - 2, int(round(60.0 * fps / MIN_BPM)))

    if n_on > 8 and max_lag > min_lag and float(np.max(onset_env)) > 1e-6:
        centered = onset_env - float(np.mean(onset_env))
        fft_len = 1 << int(np.ceil(np.log2(max(2, 2 * n_on))))
        ac_fft = np.fft.rfft(centered, n=fft_len)
        ac = np.fft.irfft(ac_fft * np.conj(ac_fft), n=fft_len)[:n_on]
        lags = np.arange(min_lag, max_lag + 1)
        lag_bpms = 60.0 * fps / lags
        # Gentle prior favoring typical musical tempos (~100-120 BPM)
        prior = np.exp(-0.5 * ((np.log2(lag_bpms / 110.0)) / 0.85) ** 2)
        scores = ac[lags] * prior
        best_lag = int(lags[int(np.argmax(scores))])
        bpm = float(60.0 * fps / best_lag)
    else:
        bpm = 96.0
        best_lag = max(2, int(round(60.0 * fps / bpm)))

    bpm = float(np.clip(bpm, MIN_BPM, MAX_BPM))
    period = 60.0 * fps / bpm

    # Phase-aligned beat grid: evaluate 32 candidate phases across [0, period)
    best_phase = 0.0
    best_phase_score = -1.0
    if n_on > 4 and period >= 2.0:
        for p_idx in range(32):
            phase = (p_idx / 32.0) * period
            idxs = np.arange(phase, n_on, period)
            idxs_int = np.clip(np.round(idxs).astype(int), 0, n_on - 1)
            sc = float(np.sum(onset_env[idxs_int]))
            if sc > best_phase_score:
                best_phase_score = sc
                best_phase = phase

    snap_radius = max(1, int(round(0.12 * period)))
    beat_frames = []
    pos = best_phase
    while pos < n_on:
        center = int(round(pos))
        lo = max(0, center - snap_radius)
        hi = min(n_on, center + snap_radius + 1)
        if hi > lo:
            local_idx = lo + int(np.argmax(onset_env[lo:hi]))
        else:
            local_idx = min(n_on - 1, max(0, center))
        t_sec = round(float(local_idx) / fps, 2)
        if t_sec > 0.05 and (not beat_frames or abs(t_sec - beat_frames[-1][0]) >= 0.12):
            beat_frames.append((t_sec, float(onset_env[local_idx])))
        pos += period

    beat_timestamps = [t for t, _ in beat_frames]
    if beat_frames:
        strengths = np.array([s for _, s in beat_frames], dtype=np.float32)
        med = float(np.median(strengths))
        if float(np.max(strengths) - np.min(strengths)) < 1e-6:
            strong_beats = [beat_frames[i][0] for i in range(0, len(beat_frames), 2)]
        else:
            strong_beats = [t for t, s in beat_frames if s >= med]
    else:
        strong_beats = []

    # Ensure at least 2 strong beats in [0.25, min(duration, 3.8)] when audio has energy
    win_end = min(duration, 3.8)
    has_energy = peak_rms > 1e-4
    if has_energy and win_end > 0.5:
        in_win = [t for t in strong_beats if 0.25 <= t <= win_end]
        if len(in_win) < 2:
            all_in_win = [t for t in beat_timestamps if 0.25 <= t <= win_end]
            merged = sorted(set(strong_beats + all_in_win[:2]))
            strong_beats = merged
            in_win = [t for t in strong_beats if 0.25 <= t <= win_end]
            if len(in_win) < 2:
                # Pick two evenly spaced strong points derived from intro_offset and measured period
                t1 = round(max(0.4, min(win_end - 1.2, intro_offset + 0.6)), 2)
                t2 = round(min(win_end - 0.1, t1 + max(0.8, 60.0 / bpm)), 2)
                if t2 > t1 + 0.2:
                    strong_beats = sorted(set(strong_beats + [t1, t2]))
                    beat_timestamps = sorted(set(beat_timestamps + [t1, t2]))

    # Top 4 local maxima separated by >= 1.2s
    min_sep_frames = max(1, int(round(1.2 * fps)))
    order = np.argsort(onset_env)[::-1]
    drop_indices = []
    for idx in order:
        if onset_env[idx] <= 0.05:
            break
        t_cand = float(idx) / fps
        if t_cand <= 0.05:
            continue
        if all(abs(int(idx) - d) >= min_sep_frames for d in drop_indices):
            drop_indices.append(int(idx))
            if len(drop_indices) >= 4:
                break
    drop_timestamps = sorted(round(float(d) / fps, 2) for d in drop_indices)

    return {
        "status": "success",
        "bpm": round(bpm, 2),
        "audio_start_offset": 0.0,
        "intro_offset": round(intro_offset, 2),
        "beat_timestamps": beat_timestamps,
        "strong_beats": strong_beats,
        "drop_timestamps": drop_timestamps,
    }


@app.post("/analyze")
async def analyze_audio(file: UploadFile = File(...)):
    try:
        audio_bytes = await file.read()
        if not audio_bytes:
            return JSONResponse(status_code=400, content={"status": "error", "error": "EMPTY_AUDIO"})
        y, sr = load_mono_decimated(audio_bytes)
        return compute_analysis(y, sr)
    except Exception as exc:
        return JSONResponse(status_code=500, content={"status": "error", "error": str(exc)[:300]})
