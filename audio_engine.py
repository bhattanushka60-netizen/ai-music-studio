"""Audio & Video DSP engine for AI Music Studio.

Uses the bundled FFmpeg binary from imageio-ffmpeg plus NumPy/SciPy STFT
processing for fast local stem separation, remix rendering, and karaoke MP4 export.
"""

from __future__ import annotations

import gc
import importlib.util
import math
import os
import re
import subprocess
import tempfile
import wave
import zipfile
from pathlib import Path
from typing import Any

import imageio_ffmpeg
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import istft, stft


MDX_MODEL_PATH = Path(__file__).resolve().parent / "models" / "UVR_MDXNET_1_9703.onnx"
_MDX_SESS = None


def get_ffmpeg() -> str:
    """Return path to the FFmpeg executable."""
    return imageio_ffmpeg.get_ffmpeg_exe()


def has_demucs() -> bool:
    """Return True if the demucs package is installed in this environment."""
    return importlib.util.find_spec("demucs") is not None


def has_mdx() -> bool:
    """Return True if onnxruntime and the UVR MDX-Net model are available."""
    return importlib.util.find_spec("onnxruntime") is not None and MDX_MODEL_PATH.exists()


def run_ffmpeg(args: list[str], cwd: str | Path | None = None, timeout: int = 600) -> subprocess.CompletedProcess[str]:
    """Execute an FFmpeg command and raise a clear RuntimeError on failure."""
    cmd = [get_ffmpeg(), "-y", *args]
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "FFmpeg failed")[-1600:]
        raise RuntimeError(f"FFmpeg error: {tail}")
    return proc


def probe_duration(input_path: str | Path) -> float:
    """Return duration in seconds by parsing FFmpeg stderr metadata."""
    proc = subprocess.run(
        [get_ffmpeg(), "-i", str(input_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr or "")
    if not match:
        return 0.0
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def decode_to_wav(input_path: str | Path, wav_path: str | Path, sample_rate: int = 44100) -> None:
    """Decode any supported audio/video file to 16-bit stereo PCM WAV."""
    run_ffmpeg(
        [
            "-i",
            str(input_path),
            "-vn",
            "-ac",
            "2",
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_s16le",
            str(wav_path),
        ]
    )


def encode_audio(wav_path: str | Path, out_path: str | Path, fmt: str = "mp3", bitrate: str = "320k") -> None:
    """Encode a WAV file to MP3 or WAV."""
    fmt_clean = fmt.lower().strip(".")
    if fmt_clean == "wav":
        run_ffmpeg(["-i", str(wav_path), "-c:a", "pcm_s16le", str(out_path)])
    else:
        run_ffmpeg(["-i", str(wav_path), "-c:a", "libmp3lame", "-b:a", bitrate, str(out_path)])


def prepare_ai_audio_clip(input_path: str | Path, out_mp3_path: str | Path, max_seconds: int = 480) -> Path:
    """Compress audio to compact 16 kHz mono 32 kbps MP3 for multimodal AI transcription."""
    out_file = Path(out_mp3_path)
    run_ffmpeg(
        [
            "-i",
            str(input_path),
            "-vn",
            "-t",
            str(max_seconds),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "32k",
            str(out_file),
        ]
    )
    return out_file


def _read_stereo_wav(wav_path: str | Path) -> tuple[int, np.ndarray]:
    """Load a 16-bit PCM WAV file into a float32 array of shape (samples, 2)."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        frames = wf.getnframes()
        raw = wf.readframes(frames)
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels == 1:
        audio = np.stack([audio, audio], axis=1)
    else:
        audio = audio.reshape(-1, channels)[:, :2]
    return sr, audio


def _write_stereo_wav(wav_path: str | Path, sr: int, audio: np.ndarray) -> None:
    """Write a float32 stereo array of shape (samples, 2) to 16-bit PCM WAV."""
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.96:
        audio = audio * (0.96 / peak)
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def compute_spectral_stems(
    audio: np.ndarray,
    sr: int,
    strength: float = 1.15,
    preserve_bass: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Separate stereo audio into (instrumental, vocals) using coherence + HPSS mid masking."""
    nperseg = 2048
    noverlap = 1536

    freqs, _, z_left = stft(audio[:, 0], fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap)
    _, _, z_right = stft(audio[:, 1], fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap)

    mid = 0.5 * (z_left + z_right)
    side = 0.5 * (z_left - z_right)

    eps = 1e-8
    mag_mid = np.abs(mid)
    mag_side = np.abs(side)
    side_ratio = float(np.mean(mag_side ** 2) / (np.mean(mag_mid ** 2) + eps))

    # Harmonic vs Percussive separation inside the vocal band protects centered snare/kick hits
    vocal_band = (freqs >= 120.0) & (freqs <= 7500.0)
    harm_weight = np.ones_like(mag_mid, dtype=np.float32)
    if np.any(vocal_band):
        band_mag = mag_mid[vocal_band]
        harm = median_filter(band_mag, size=(1, 13))
        perc = median_filter(band_mag, size=(13, 1))
        harm_ratio = (harm ** 2) / (harm ** 2 + perc ** 2 + eps)
        harm_weight[vocal_band] = 0.42 + 0.58 * harm_ratio

    # Frequency weighting: preserve sub-bass/kick below ~140 Hz and shimmer above ~7.5 kHz
    freq_weight = np.ones_like(freqs, dtype=np.float32)
    if preserve_bass:
        low_ramp = np.clip((freqs - 110.0) / 85.0, 0.0, 1.0)
        freq_weight *= 0.5 - 0.5 * np.cos(np.pi * low_ramp)
    high_ramp = np.clip(1.0 - (freqs - 7200.0) / 3000.0, 0.25, 1.0)
    freq_weight *= high_ramp
    freq_weight = freq_weight[:, None]

    strength_clamped = float(np.clip(strength, 0.0, 1.40))

    if side_ratio < 0.012:
        # Mono / dual-mono input: target vocal formants strongly while preserving drums/bass
        mono_band = ((freqs >= 190.0) & (freqs <= 4800.0)).astype(np.float32)[:, None]
        vocal_mask = np.clip(harm_weight * mono_band * 0.88 * strength_clamped, 0.0, 0.93)
    else:
        # Full vocal kill: high coherence suppresses center vocals completely; protect only sharp drum transients
        denom = (np.abs(z_left) ** 2) + (np.abs(z_right) ** 2) + eps
        coherence = np.clip(2.0 * np.real(z_left * np.conj(z_right)) / denom, 0.0, 1.0)
        center_score = np.clip((coherence - 0.22) / 0.50, 0.0, 1.0) ** 0.75
        # Only soften cut on strong percussive drum hits (harm_weight < 0.55)
        transient_guard = np.where(harm_weight < 0.55, 0.72, 1.0).astype(np.float32)
        vocal_mask = np.clip(center_score * transient_guard * freq_weight * strength_clamped, 0.0, 0.996)

        # Suppress residual stereo vocal reverb tails in 260 Hz - 3800 Hz when center vocal is active
        reverb_band = ((freqs >= 260.0) & (freqs <= 3800.0)).astype(np.float32)[:, None]
        side_atten = 1.0 - np.clip(0.42 * center_score * reverb_band * min(strength_clamped, 1.15), 0.0, 0.55)
        side = side * side_atten

    z_vocals_mid = mid * vocal_mask
    z_inst_mid = mid * (1.0 - vocal_mask)

    z_inst_l = z_inst_mid + side
    z_inst_r = z_inst_mid - side

    _, inst_l = istft(z_inst_l, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap)
    _, inst_r = istft(z_inst_r, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap)
    _, voc_m = istft(z_vocals_mid, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap)

    target_len = audio.shape[0]
    inst = np.stack([inst_l[:target_len], inst_r[:target_len]], axis=1).astype(np.float32)
    vocals = np.stack([voc_m[:target_len], voc_m[:target_len]], axis=1).astype(np.float32)
    return inst, vocals


def separate_wav_streaming(
    src_wav: str | Path,
    inst_wav: str | Path,
    voc_wav: str | Path | None = None,
    strength: float = 1.15,
    preserve_bass: bool = True,
    chunk_seconds: int = 12,
) -> None:
    """Stream-process a stereo WAV in small overlapping chunks to keep peak RAM under ~45 MB."""
    with wave.open(str(src_wav), "rb") as wf_in:
        sr = wf_in.getframerate()
        channels = wf_in.getnchannels()
        total_frames = wf_in.getnframes()

        chunk_frames = max(sr * chunk_seconds, 44100)
        pad_frames = 4096

        wf_inst = wave.open(str(inst_wav), "wb")
        wf_inst.setnchannels(2)
        wf_inst.setsampwidth(2)
        wf_inst.setframerate(sr)

        wf_voc = None
        if voc_wav is not None:
            wf_voc = wave.open(str(voc_wav), "wb")
            wf_voc.setnchannels(2)
            wf_voc.setsampwidth(2)
            wf_voc.setframerate(sr)

        try:
            for pos in range(0, total_frames, chunk_frames):
                read_start = max(0, pos - pad_frames)
                read_end = min(total_frames, pos + chunk_frames + pad_frames)
                wf_in.setpos(read_start)
                raw = wf_in.readframes(read_end - read_start)
                arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if channels == 1:
                    chunk_audio = np.stack([arr, arr], axis=1)
                else:
                    chunk_audio = arr.reshape(-1, channels)[:, :2]

                inst_chunk, voc_chunk = compute_spectral_stems(
                    chunk_audio, sr, strength=strength, preserve_bass=preserve_bass
                )

                left_trim = pos - read_start
                valid_len = min(chunk_frames, total_frames - pos)
                inst_valid = np.clip(inst_chunk[left_trim : left_trim + valid_len], -0.98, 0.98)
                wf_inst.writeframes((inst_valid * 32767.0).astype(np.int16).tobytes())

                if wf_voc is not None:
                    voc_valid = np.clip(voc_chunk[left_trim : left_trim + valid_len], -0.98, 0.98)
                    wf_voc.writeframes((voc_valid * 32767.0).astype(np.int16).tobytes())
        finally:
            wf_inst.close()
            if wf_voc is not None:
                wf_voc.close()
            gc.collect()


def separate_vocals_spectral(
    input_path: str | Path,
    out_dir: str | Path,
    strength: float = 1.15,
    preserve_bass: bool = True,
    out_format: str = "mp3",
) -> dict[str, Path]:
    """Run low-RAM streaming STFT spectral separation and write instrumental, vocals, and ZIP."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="aimusic-sep-") as tmp:
        tmp_dir = Path(tmp)
        src_wav = tmp_dir / "source.wav"
        decode_to_wav(input_path, src_wav, sample_rate=44100)

        inst_wav = tmp_dir / "instrumental.wav"
        voc_wav = tmp_dir / "vocals.wav"
        separate_wav_streaming(src_wav, inst_wav, voc_wav, strength=strength, preserve_bass=preserve_bass)

        fmt = "wav" if out_format.lower() == "wav" else "mp3"
        inst_final = out_path / f"instrumental.{fmt}"
        voc_final = out_path / f"vocals.{fmt}"
        encode_audio(inst_wav, inst_final, fmt=fmt)
        encode_audio(voc_wav, voc_final, fmt=fmt)

        zip_path = out_path / "AI_Music_Stems.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(inst_final, inst_final.name)
            zf.write(voc_final, voc_final.name)

    return {"instrumental": inst_final, "vocals": voc_final, "zip": zip_path}


def _get_mdx_session():
    """Load and cache the UVR MDX-Net ONNX InferenceSession."""
    global _MDX_SESS
    if _MDX_SESS is None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(4, max(1, os.cpu_count() or 2))
        opts.inter_op_num_threads = 1
        _MDX_SESS = ort.InferenceSession(str(MDX_MODEL_PATH), sess_options=opts, providers=["CPUExecutionProvider"])
    return _MDX_SESS


def separate_vocals_mdx(
    input_path: str | Path,
    out_dir: str | Path,
    out_format: str = "mp3",
    clean_residual: bool = True,
) -> dict[str, Path]:
    """Run neural AI vocal separation using UVR MDX-Net (ONNX Runtime) for studio-clean karaoke."""
    if not has_mdx():
        raise RuntimeError("ONNX Runtime or UVR MDX-Net model is not installed.")

    n_fft = 6144
    hop = 1024
    dim_f = 2048
    dim_t = 256
    compensate = 1.035
    chunk_samples = (dim_t - 1) * hop  # 261120
    half_pad = n_fft // 2  # 3072
    step = chunk_samples // 2  # 130560
    keep_start = chunk_samples // 4  # 65280
    win = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    win_sq = win * win

    sess = _get_mdx_session()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    def _run_chunk(stereo_chunk: np.ndarray) -> np.ndarray:
        padded = np.pad(stereo_chunk, ((0, 0), (half_pad, half_pad)), mode="constant")
        frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft, axis=1)[:, ::hop, :]
        spec = np.fft.rfft(frames * win[None, None, :], axis=-1)
        spec = np.transpose(spec, (0, 2, 1))  # (2, 3073, 256)
        crop = spec[:, :dim_f, :]
        x_in = np.stack([crop[0].real, crop[0].imag, crop[1].real, crop[1].imag], axis=0)[None, ...].astype(np.float32)
        pred = sess.run(None, {"input": x_in})[0][0]

        voc_spec = np.zeros_like(spec)
        voc_spec[0, :dim_f, :] = pred[0] + 1j * pred[1]
        voc_spec[1, :dim_f, :] = pred[2] + 1j * pred[3]

        t_frames = np.fft.irfft(np.transpose(voc_spec, (0, 2, 1)), n=n_fft, axis=-1).astype(np.float32) * win[None, None, :]
        out_len = chunk_samples + 2 * half_pad
        out_buf = np.zeros((2, out_len), dtype=np.float32)
        w_sum = np.zeros(out_len, dtype=np.float32)
        for i in range(dim_t):
            s = i * hop
            out_buf[:, s : s + n_fft] += t_frames[:, i, :]
            w_sum[s : s + n_fft] += win_sq
        out_buf /= np.maximum(w_sum[None, :], 1e-8)
        return out_buf[:, half_pad : half_pad + chunk_samples] * compensate

    with tempfile.TemporaryDirectory(prefix="aimusic-mdx-") as tmp:
        tmp_dir = Path(tmp)
        src_wav = tmp_dir / "source.wav"
        decode_to_wav(input_path, src_wav, sample_rate=44100)

        inst_wav = tmp_dir / "instrumental.wav"
        voc_wav = tmp_dir / "vocals.wav"

        with wave.open(str(src_wav), "rb") as wf_in:
            sr = wf_in.getframerate()
            channels = wf_in.getnchannels()
            total_frames = wf_in.getnframes()

            wf_inst = wave.open(str(inst_wav), "wb")
            wf_inst.setnchannels(2)
            wf_inst.setsampwidth(2)
            wf_inst.setframerate(sr)

            wf_voc = wave.open(str(voc_wav), "wb")
            wf_voc.setnchannels(2)
            wf_voc.setsampwidth(2)
            wf_voc.setframerate(sr)

            try:
                for pos in range(0, total_frames, step):
                    # Read [pos - keep_start, pos - keep_start + chunk_samples)
                    win_start = pos - keep_start
                    win_end = win_start + chunk_samples
                    read_start = max(0, win_start)
                    read_end = min(total_frames, win_end)
                    wf_in.setpos(read_start)
                    raw = wf_in.readframes(read_end - read_start)
                    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                    if channels == 1:
                        seg = np.stack([arr, arr], axis=0)
                    else:
                        seg = arr.reshape(-1, channels)[:, :2].T

                    pad_l = read_start - win_start
                    pad_r = win_end - read_end
                    if pad_l > 0 or pad_r > 0:
                        seg = np.pad(seg, ((0, 0), (pad_l, pad_r)), mode="constant")

                    voc_chunk = _run_chunk(seg)
                    inst_chunk = seg - voc_chunk

                    valid_len = min(step, total_frames - pos)
                    voc_valid = voc_chunk[:, keep_start : keep_start + valid_len].T
                    inst_valid = inst_chunk[:, keep_start : keep_start + valid_len].T

                    if clean_residual:
                        inst_valid, _ = compute_spectral_stems(inst_valid, sr, strength=0.35, preserve_bass=True)

                    wf_inst.writeframes((np.clip(inst_valid, -0.98, 0.98) * 32767.0).astype(np.int16).tobytes())
                    wf_voc.writeframes((np.clip(voc_valid, -0.98, 0.98) * 32767.0).astype(np.int16).tobytes())
            finally:
                wf_inst.close()
                wf_voc.close()
                gc.collect()

        fmt = "wav" if out_format.lower() == "wav" else "mp3"
        inst_final = out_path / f"instrumental.{fmt}"
        voc_final = out_path / f"vocals.{fmt}"
        encode_audio(inst_wav, inst_final, fmt=fmt)
        encode_audio(voc_wav, voc_final, fmt=fmt)

        zip_path = out_path / "AI_Music_Stems.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(inst_final, inst_final.name)
            zf.write(voc_final, voc_final.name)

    return {"instrumental": inst_final, "vocals": voc_final, "zip": zip_path}


def separate_vocals_demucs(
    input_path: str | Path,
    out_dir: str | Path,
    out_format: str = "mp3",
    model: str = "htdemucs",
) -> dict[str, Path]:
    """Run neural vocal separation via Demucs CLI when installed."""
    if not has_demucs():
        raise RuntimeError("Demucs is not installed in this Python environment.")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="aimusic-demucs-") as tmp:
        tmp_dir = Path(tmp)
        stems_dir = tmp_dir / "stems"
        stems_dir.mkdir()
        cmd = [
            os.sys.executable,
            "-m",
            "demucs",
            "--two-stems=vocals",
            "-n",
            model,
            "-o",
            str(stems_dir),
            str(input_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        if proc.returncode != 0:
            raise RuntimeError((proc.stderr or proc.stdout or "Demucs failed")[-1500:])

        voc_candidates = list(stems_dir.rglob("vocals.wav"))
        no_voc_candidates = list(stems_dir.rglob("no_vocals.wav"))
        if not voc_candidates or not no_voc_candidates:
            raise RuntimeError("Demucs output stems were not found.")

        fmt = "wav" if out_format.lower() == "wav" else "mp3"
        inst_final = out_path / f"instrumental.{fmt}"
        voc_final = out_path / f"vocals.{fmt}"
        encode_audio(no_voc_candidates[0], inst_final, fmt=fmt)
        encode_audio(voc_candidates[0], voc_final, fmt=fmt)

        zip_path = out_path / "AI_Music_Stems.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(inst_final, inst_final.name)
            zf.write(voc_final, voc_final.name)

    return {"instrumental": inst_final, "vocals": voc_final, "zip": zip_path}


def _get_mdx_session():
    """Load and cache the UVR MDX-Net ONNX InferenceSession."""
    global _MDX_SESS
    if _MDX_SESS is None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(4, max(1, os.cpu_count() or 2))
        opts.inter_op_num_threads = 1
        _MDX_SESS = ort.InferenceSession(str(MDX_MODEL_PATH), sess_options=opts, providers=["CPUExecutionProvider"])
    return _MDX_SESS


def separate_vocals_mdx(
    input_path: str | Path,
    out_dir: str | Path,
    out_format: str = "mp3",
    clean_residual: bool = True,
) -> dict[str, Path]:
    """Run neural AI vocal separation using UVR MDX-Net (ONNX Runtime) for studio-clean karaoke."""
    if not has_mdx():
        raise RuntimeError("ONNX Runtime or UVR MDX-Net model is not installed.")

    n_fft = 6144
    hop = 1024
    dim_f = 2048
    dim_t = 256
    compensate = 1.035
    chunk_samples = (dim_t - 1) * hop  # 261120
    half_pad = n_fft // 2  # 3072
    step = chunk_samples // 2  # 130560
    keep_start = chunk_samples // 4  # 65280
    win = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    win_sq = win * win

    sess = _get_mdx_session()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    def _run_chunk(stereo_chunk: np.ndarray) -> np.ndarray:
        padded = np.pad(stereo_chunk, ((0, 0), (half_pad, half_pad)), mode="constant")
        frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft, axis=1)[:, ::hop, :]
        spec = np.fft.rfft(frames * win[None, None, :], axis=-1)
        spec = np.transpose(spec, (0, 2, 1))  # (2, 3073, 256)
        crop = spec[:, :dim_f, :]
        x_in = np.stack([crop[0].real, crop[0].imag, crop[1].real, crop[1].imag], axis=0)[None, ...].astype(np.float32)
        pred = sess.run(None, {"input": x_in})[0][0]

        voc_spec = np.zeros_like(spec)
        voc_spec[0, :dim_f, :] = pred[0] + 1j * pred[1]
        voc_spec[1, :dim_f, :] = pred[2] + 1j * pred[3]

        t_frames = np.fft.irfft(np.transpose(voc_spec, (0, 2, 1)), n=n_fft, axis=-1).astype(np.float32) * win[None, None, :]
        out_len = chunk_samples + 2 * half_pad
        out_buf = np.zeros((2, out_len), dtype=np.float32)
        w_sum = np.zeros(out_len, dtype=np.float32)
        for i in range(dim_t):
            s = i * hop
            out_buf[:, s : s + n_fft] += t_frames[:, i, :]
            w_sum[s : s + n_fft] += win_sq
        out_buf /= np.maximum(w_sum[None, :], 1e-8)
        return out_buf[:, half_pad : half_pad + chunk_samples] * compensate

    with tempfile.TemporaryDirectory(prefix="aimusic-mdx-") as tmp:
        tmp_dir = Path(tmp)
        src_wav = tmp_dir / "source.wav"
        decode_to_wav(input_path, src_wav, sample_rate=44100)

        inst_wav = tmp_dir / "instrumental.wav"
        voc_wav = tmp_dir / "vocals.wav"

        with wave.open(str(src_wav), "rb") as wf_in:
            sr = wf_in.getframerate()
            channels = wf_in.getnchannels()
            total_frames = wf_in.getnframes()

            wf_inst = wave.open(str(inst_wav), "wb")
            wf_inst.setnchannels(2)
            wf_inst.setsampwidth(2)
            wf_inst.setframerate(sr)

            wf_voc = wave.open(str(voc_wav), "wb")
            wf_voc.setnchannels(2)
            wf_voc.setsampwidth(2)
            wf_voc.setframerate(sr)

            try:
                for pos in range(0, total_frames, step):
                    # Read [pos - keep_start, pos - keep_start + chunk_samples)
                    win_start = pos - keep_start
                    win_end = win_start + chunk_samples
                    read_start = max(0, win_start)
                    read_end = min(total_frames, win_end)
                    wf_in.setpos(read_start)
                    raw = wf_in.readframes(read_end - read_start)
                    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                    if channels == 1:
                        seg = np.stack([arr, arr], axis=0)
                    else:
                        seg = arr.reshape(-1, channels)[:, :2].T

                    pad_l = read_start - win_start
                    pad_r = win_end - read_end
                    if pad_l > 0 or pad_r > 0:
                        seg = np.pad(seg, ((0, 0), (pad_l, pad_r)), mode="constant")

                    voc_chunk = _run_chunk(seg)
                    inst_chunk = seg - voc_chunk

                    valid_len = min(step, total_frames - pos)
                    voc_valid = voc_chunk[:, keep_start : keep_start + valid_len].T
                    inst_valid = inst_chunk[:, keep_start : keep_start + valid_len].T

                    if clean_residual:
                        inst_valid, _ = compute_spectral_stems(inst_valid, sr, strength=0.35, preserve_bass=True)

                    wf_inst.writeframes((np.clip(inst_valid, -0.98, 0.98) * 32767.0).astype(np.int16).tobytes())
                    wf_voc.writeframes((np.clip(voc_valid, -0.98, 0.98) * 32767.0).astype(np.int16).tobytes())
            finally:
                wf_inst.close()
                wf_voc.close()
                gc.collect()

        fmt = "wav" if out_format.lower() == "wav" else "mp3"
        inst_final = out_path / f"instrumental.{fmt}"
        voc_final = out_path / f"vocals.{fmt}"
        encode_audio(inst_wav, inst_final, fmt=fmt)
        encode_audio(voc_wav, voc_final, fmt=fmt)

        zip_path = out_path / "AI_Music_Stems.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(inst_final, inst_final.name)
            zf.write(voc_final, voc_final.name)

    return {"instrumental": inst_final, "vocals": voc_final, "zip": zip_path}


def _atempo_chain(factor: float) -> list[str]:
    """Build chained FFmpeg atempo filters for factors outside [0.5, 2.0]."""
    filters: list[str] = []
    remaining = factor
    while remaining > 2.0:
        filters.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        filters.append("atempo=0.5")
        remaining /= 0.5
    filters.append(f"atempo={remaining:.4f}")
    return filters


def render_remix_ffmpeg(input_path: str | Path, out_path: str | Path, params: dict[str, Any]) -> Path:
    """Render a high-quality MP3 or WAV remix using spectral vocal reduction + FFmpeg DSP."""
    bass_db = float(np.clip(float(params.get("bass_db", 0.0)), -15.0, 15.0))
    mid_db = float(np.clip(float(params.get("mid_db", 0.0)), -15.0, 15.0))
    treble_db = float(np.clip(float(params.get("treble_db", 0.0)), -15.0, 15.0))
    tempo = float(np.clip(float(params.get("tempo", 1.0)), 0.5, 1.75))
    pitch_semitones = float(np.clip(float(params.get("pitch_semitones", 0.0)), -12.0, 12.0))
    preserve_pitch = bool(params.get("preserve_pitch", True))
    reverb = float(np.clip(float(params.get("reverb", 0.0)), 0.0, 100.0))
    echo = float(np.clip(float(params.get("echo", 0.0)), 0.0, 100.0))
    vocal_cut = float(np.clip(float(params.get("vocal_cut", 0.0)), 0.0, 100.0))
    stereo_width = float(np.clip(float(params.get("stereo_width", 0.0)), 0.0, 100.0))
    normalize = bool(params.get("normalize", True))
    out_fmt = "wav" if str(params.get("format", "mp3")).lower() == "wav" else "mp3"

    with tempfile.TemporaryDirectory(prefix="aimusic-remix-") as tmp:
        tmp_dir = Path(tmp)
        work_wav = tmp_dir / "source.wav"
        decode_to_wav(input_path, work_wav, sample_rate=44100)

        if vocal_cut > 2.0:
            cut_wav = tmp_dir / "cut.wav"
            separate_wav_streaming(
                work_wav,
                cut_wav,
                voc_wav=None,
                strength=(vocal_cut / 100.0) * 1.15,
                preserve_bass=True,
            )
            work_wav = cut_wav

        filters: list[str] = []

        if abs(bass_db) > 0.1:
            filters.append(f"bass=g={bass_db:.2f}:f=150:w=0.6")
        if abs(mid_db) > 0.1:
            filters.append(f"equalizer=f=1000:t=q:w=1.0:g={mid_db:.2f}")
        if abs(treble_db) > 0.1:
            filters.append(f"treble=g={treble_db:.2f}:f=4000:w=0.6")

        if preserve_pitch:
            if abs(tempo - 1.0) > 0.01 or abs(pitch_semitones) > 0.05:
                pitch_ratio = 2.0 ** (pitch_semitones / 12.0)
                filters.append(f"rubberband=tempo={tempo:.4f}:pitch={pitch_ratio:.4f}")
        else:
            # Classic vinyl/tape speed: tempo shifts pitch proportionally, plus optional pitch offset
            total_rate = tempo * (2.0 ** (pitch_semitones / 12.0))
            if abs(total_rate - 1.0) > 0.01:
                new_sr = max(8000, int(44100 * total_rate))
                filters.append(f"asetrate={new_sr},aresample=44100")

        if stereo_width > 1.0:
            slev = 1.0 + (stereo_width / 100.0) * 0.9
            filters.append(f"stereotools=mlev=1.0:slev={slev:.2f}")

        if reverb > 1.0:
            r = reverb / 100.0
            d1 = round(0.32 * r, 3)
            d2 = round(0.22 * r, 3)
            d3 = round(0.14 * r, 3)
            in_gain = round(max(0.55, 0.92 - 0.22 * r), 3)
            filters.append(f"aecho={in_gain}:0.88:42|88|155:{d1}|{d2}|{d3}")

        if echo > 1.0:
            e = echo / 100.0
            e1 = round(0.42 * e, 3)
            e2 = round(0.22 * e, 3)
            filters.append(f"aecho=0.85:0.75:260|520:{e1}|{e2}")

        if normalize:
            filters.append("loudnorm=I=-14:TP=-1.2:LRA=11")

        out_file = Path(out_path)
        args = ["-i", str(work_wav)]
        if filters:
            args.extend(["-af", ",".join(filters)])
        if out_fmt == "wav":
            args.extend(["-c:a", "pcm_s16le", str(out_file)])
        else:
            args.extend(["-c:a", "libmp3lame", "-b:a", "320k", str(out_file)])

        run_ffmpeg(args)
        return out_file


def _format_ass_time(seconds: float) -> str:
    """Format seconds into ASS timestamp H:MM:SS.CC."""
    sec = max(0.0, float(seconds))
    hours = int(sec // 3600)
    minutes = int((sec % 3600) // 60)
    rem = sec % 60
    return f"{hours}:{minutes:02d}:{rem:05.2f}"


def _ass_escape(text: str) -> str:
    """Escape ASS override braces and newlines safely."""
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}").replace("\n", "\\N")


def build_ass_subtitles(
    lines: list[dict[str, Any]],
    title: str,
    out_ass_path: str | Path,
    duration: float,
) -> None:
    """Create a UTF-8 ASS karaoke subtitle file supporting any Unicode language."""
    header = f"""[Script Info]
Title: {_ass_escape(title or 'AI Music Studio Karaoke')}
ScriptType: v4.00+
PlayResX: 854
PlayResY: 480
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Title,Sans,22,&H00E8E2FF,&H000000FF,&H00120E24,&H80000000,-1,0,0,0,100,100,1,0,1,2,1,8,32,32,20,1
Style: Prev,Sans,21,&H889994B8,&H000000FF,&H00100D1E,&H44000000,0,0,0,0,100,100,0,0,1,2,0,8,40,40,112,1
Style: Active,Sans,36,&H00D4F725,&H008C5CF6,&H00100D1E,&H88000000,-1,0,0,0,100,100,0,0,1,3,2,5,40,40,26,1
Style: Next,Sans,22,&H66DDD8F8,&H000000FF,&H00100D1E,&H66000000,0,0,0,0,100,100,0,0,1,2,1,2,40,40,95,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []
    if title:
        events.append(
            f"Dialogue: 0,0:00:00.00,{_format_ass_time(max(duration, 10.0))},Title,,0,0,0,,{_ass_escape(title)}"
        )

    sorted_lines = sorted(
        [item for item in lines if str(item.get("text", "")).strip()],
        key=lambda item: float(item.get("time", 0.0)),
    )

    for idx, item in enumerate(sorted_lines):
        start = max(0.0, float(item.get("time", 0.0)))
        if idx + 1 < len(sorted_lines):
            end = max(start + 0.6, float(sorted_lines[idx + 1].get("time", start + 4.0)))
        else:
            end = max(start + 4.0, duration)

        if idx > 0:
            prev_text = _ass_escape(str(sorted_lines[idx - 1]["text"]).strip())
            events.append(
                f"Dialogue: 1,{_format_ass_time(start)},{_format_ass_time(end)},Prev,,0,0,0,,{prev_text}"
            )

        text = _ass_escape(str(item["text"]).strip())
        events.append(
            f"Dialogue: 2,{_format_ass_time(start)},{_format_ass_time(end)},Active,,0,0,0,,{{\\fad(120,120)}}{text}"
        )

        if idx + 1 < len(sorted_lines):
            next_text = _ass_escape(str(sorted_lines[idx + 1]["text"]).strip())
            events.append(
                f"Dialogue: 1,{_format_ass_time(start)},{_format_ass_time(end)},Next,,0,0,0,,{next_text}"
            )

    Path(out_ass_path).write_text(header + "\n".join(events) + "\n", encoding="utf-8-sig")


def render_karaoke_video(
    audio_path: str | Path,
    lines: list[dict[str, Any]],
    title: str,
    out_mp4_path: str | Path,
) -> Path:
    """Render an 854x480 MP4 karaoke video with live spectrum visualizer and burned-in lyrics."""
    duration = max(probe_duration(audio_path), 5.0)
    out_file = Path(out_mp4_path)

    with tempfile.TemporaryDirectory(prefix="aimusic-kvid-") as tmp:
        tmp_dir = Path(tmp)
        ass_name = "karaoke.ass"
        build_ass_subtitles(lines, title, tmp_dir / ass_name, duration)

        # Low-RAM dark backdrop + live frequency visualizer + ASS scrolling lyrics
        filter_complex = (
            f"color=c=#0d0b1a:s=854x480:r=15:d={duration:.3f}[bg];"
            f"[0:a]showfreqs=s=854x110:mode=bar:ascale=log:fscale=log:colors=#8c5cf6|#25c9b8[spec];"
            f"[bg][spec]overlay=0:370:shortest=1[v0];"
            f"[v0]ass={ass_name}[v]"
        )

        run_ffmpeg(
            [
                "-i",
                str(Path(audio_path).resolve()),
                "-filter_complex",
                filter_complex,
                "-map",
                "[v]",
                "-map",
                "0:a",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-threads",
                "1",
                "-crf",
                "24",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "160k",
                "-shortest",
                str(out_file.resolve()),
            ],
            cwd=tmp_dir,
            timeout=900,
        )
    return out_file


def generate_demo_track(out_path: str | Path) -> Path:
    """Synthesize a clean 16-second stereo demo song with center lead + stereo chords + drums."""
    sr = 44100
    duration = 16.0
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False, dtype=np.float32)

    bpm = 110.0
    beat_sec = 60.0 / bpm
    beat_idx = np.floor(t / beat_sec).astype(np.int32)
    beat_phase = (t % beat_sec) / beat_sec

    # 4-bar chord progression (Am - F - C - G)
    chords = [
        [220.00, 261.63, 329.63],
        [174.61, 220.00, 261.63],
        [261.63, 329.63, 392.00],
        [196.00, 246.94, 293.66],
    ]
    roots = [110.0, 87.31, 130.81, 98.00]
    bar = (beat_idx // 4) % 4

    pad_l = np.zeros_like(t)
    pad_r = np.zeros_like(t)
    bass = np.zeros_like(t)

    for b_idx in range(4):
        mask = bar == b_idx
        t_seg = t[mask]
        root = roots[b_idx]
        bass[mask] = 0.28 * np.sin(2 * math.pi * root * t_seg) * np.exp(-2.2 * beat_phase[mask])
        for n_i, freq in enumerate(chords[b_idx]):
            detune = 1.0 + (n_i - 1) * 0.003
            pad_l[mask] += 0.11 * np.sin(2 * math.pi * freq * detune * t_seg)
            pad_r[mask] += 0.11 * np.sin(2 * math.pi * freq / detune * t_seg)

    # Kick on every beat, snare on 2 & 4, hi-hat on eighth notes
    kick_env = np.exp(-16.0 * beat_phase)
    kick_freq = 52.0 + 95.0 * np.exp(-28.0 * beat_phase)
    kick = 0.42 * np.sin(2 * math.pi * kick_freq * beat_phase * beat_sec) * kick_env

    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 1.0, t.shape[0]).astype(np.float32)
    snare_mask = (beat_idx % 2) == 1
    snare = np.where(snare_mask, 0.22 * noise * np.exp(-18.0 * beat_phase), 0.0)
    hat_phase = (t % (beat_sec * 0.5)) / (beat_sec * 0.5)
    hat = 0.08 * np.diff(noise, prepend=0.0) * np.exp(-26.0 * hat_phase)

    # Center-panned vocal-like lead melody (great for testing Vocal Cut / Karaoke!)
    melody_notes = [440.0, 523.25, 659.25, 587.33, 523.25, 493.88, 440.0, 392.0]
    step_idx = (np.floor(t / (beat_sec * 0.5)).astype(np.int32)) % len(melody_notes)
    lead_freq = np.array([melody_notes[i] for i in step_idx], dtype=np.float32)
    vibrato = 1.0 + 0.006 * np.sin(2 * math.pi * 5.5 * t)
    lead_env = 0.55 + 0.45 * np.sin(math.pi * hat_phase)
    lead = 0.26 * (
        0.75 * np.sin(2 * math.pi * lead_freq * vibrato * t)
        + 0.25 * np.sin(4 * math.pi * lead_freq * vibrato * t)
    ) * lead_env

    # Stereo shimmer pad + wide hi-hats + center kick/bass/lead
    left = 0.85 * pad_l + 0.25 * pad_r + bass + kick + 0.8 * snare + 1.1 * hat + lead
    right = 0.25 * pad_l + 0.85 * pad_r + bass + kick + 1.1 * snare + 0.6 * hat + lead

    stereo = np.stack([left, right], axis=1).astype(np.float32)
    stereo *= np.minimum(1.0, t[:, None] / 0.15) * np.minimum(1.0, (duration - t[:, None]) / 0.4)

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="aimusic-demo-") as tmp:
        wav_tmp = Path(tmp) / "demo.wav"
        _write_stereo_wav(wav_tmp, sr, stereo)
        encode_audio(wav_tmp, out_file, fmt="mp3" if out_file.suffix.lower() == ".mp3" else "wav")
    return out_file
