"""AI Music Studio — Local & Mobile-Friendly Flask Backend.

Serves the Studio web app and powers local FFmpeg remix rendering,
spectral/Demucs vocal separation, synced MP4 karaoke video export,
and any-language Gemini AI lyrics generation.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv, set_key
from flask import Flask, jsonify, request, send_file, send_from_directory
from werkzeug.utils import secure_filename

import audio_engine
import gemini_client

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
JOBS_DIR = BASE_DIR / "jobs"
STATIC_DIR = BASE_DIR / "static"

load_dotenv(ENV_PATH, override=True)
JOBS_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac", ".webm", ".mp4"}
MAX_UPLOAD_BYTES = 120 * 1024 * 1024
MIME_BY_EXT = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".zip": "application/zip",
    ".mp4": "video/mp4",
}

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES


@app.after_request
def add_cors_headers(response):
    """Allow cross-origin requests and prevent MIME sniffing on downloads."""
    response.headers["Access-Control-Allow-Origin"] = os.getenv("CORS_ORIGINS", "*")
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, X-Gemini-Api-Key, X-Gemini-Model"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.errorhandler(413)
def handle_too_large(_err):
    """Return JSON instead of HTML when an upload exceeds MAX_CONTENT_LENGTH."""
    return jsonify({"detail": "Uploaded audio file exceeds the 120 MB limit."}), 413


@app.errorhandler(500)
def handle_server_error(err):
    """Return JSON instead of HTML on unexpected server errors."""
    return jsonify({"detail": f"Server error: {err}"}), 500


def _req_gemini_key() -> str:
    """Resolve Gemini API key from server environment or per-browser header fallback."""
    return (os.getenv("GEMINI_API_KEY", "").strip() or request.headers.get("X-Gemini-Api-Key", "").strip())


def _req_gemini_model() -> str:
    """Resolve Gemini model from request header or server environment."""
    return (request.headers.get("X-Gemini-Model", "").strip() or os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip())


def _cleanup_old_jobs(max_age_seconds: int = 7200) -> None:
    """Remove temporary job directories older than max_age_seconds."""
    now = time.time()
    for entry in JOBS_DIR.iterdir():
        if entry.name == "demo" or not entry.is_dir():
            continue
        try:
            if now - entry.stat().st_mtime > max_age_seconds:
                shutil.rmtree(entry, ignore_errors=True)
        except OSError:
            pass


def _get_lan_ip() -> str | None:
    """Best-effort LAN IPv4 discovery for opening the studio on mobile Chrome."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("192.0.2.1", 80))
        return sock.getsockname()[0]
    except OSError:
        return None
    finally:
        sock.close()


def _mask_key(value: str) -> str:
    """Mask an API key for safe display."""
    clean = value.strip()
    if not clean:
        return ""
    if len(clean) <= 10:
        return "*" * len(clean)
    return f"{clean[:6]}...{clean[-4:]}"


def _save_upload(field_name: str = "file") -> tuple[Path, Path]:
    """Validate and save an uploaded audio file into a fresh job directory."""
    if field_name not in request.files:
        raise ValueError("No audio file uploaded.")
    upload = request.files[field_name]
    raw_name = upload.filename or "audio.mp3"
    safe_name = secure_filename(raw_name) or "audio.mp3"
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_AUDIO_EXTS:
        raise ValueError(f"Unsupported audio format '{ext}'. Supported: {', '.join(sorted(ALLOWED_AUDIO_EXTS))}")

    _cleanup_old_jobs()
    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    input_path = job_dir / f"input{ext}"
    upload.save(str(input_path))
    return job_dir, input_path


@app.route("/")
def index():
    """Serve the main AI Music Studio web application."""
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/manifest.json")
def manifest():
    """Serve PWA web manifest for Android app installation."""
    return send_from_directory(STATIC_DIR, "manifest.json", mimetype="application/manifest+json")


@app.route("/sw.js")
def service_worker():
    """Serve root-scoped PWA service worker."""
    return send_from_directory(STATIC_DIR, "sw.js", mimetype="application/javascript")


@app.route("/health", methods=["GET"])
def health():
    """Return backend capabilities and configuration status."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    lan_ip = _get_lan_ip()
    port = int(os.getenv("PORT", "5000"))
    urls = [f"http://localhost:{port}"]
    if lan_ip and not lan_ip.startswith("127."):
        urls.append(f"http://{lan_ip}:{port}")

    return jsonify(
        {
            "status": "ok",
            "app": "AI Music Studio",
            "ffmpeg": "ready",
            "mdx_neural": "ready" if audio_engine.has_mdx() else "unavailable",
            "spectral_separation": "ready",
            "demucs": "installed" if audio_engine.has_demucs() else "optional (not installed)",
            "lyrics": "Gemini API configured" if key else "Gemini API key not set (manual/offline mode active)",
            "gemini_configured": bool(key),
            "gemini_model": os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
            "urls": urls,
        }
    )


@app.route("/api/settings", methods=["GET", "POST", "OPTIONS"])
def settings():
    """Inspect or update local Gemini API settings stored in .env."""
    if request.method == "OPTIONS":
        return ("", 204)

    if request.method == "GET":
        key = os.getenv("GEMINI_API_KEY", "").strip()
        return jsonify(
            {
                "gemini_configured": bool(key),
                "gemini_key_masked": _mask_key(key),
                "gemini_model": os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
            }
        )

    data = request.get_json(silent=True) or {}
    if not ENV_PATH.exists():
        ENV_PATH.write_text("", encoding="utf-8")

    if "gemini_api_key" in data:
        new_key = str(data["gemini_api_key"]).strip()
        set_key(str(ENV_PATH), "GEMINI_API_KEY", new_key)
        os.environ["GEMINI_API_KEY"] = new_key

    if "gemini_model" in data and str(data["gemini_model"]).strip():
        model = str(data["gemini_model"]).strip()
        set_key(str(ENV_PATH), "GEMINI_MODEL", model)
        os.environ["GEMINI_MODEL"] = model

    key = os.getenv("GEMINI_API_KEY", "").strip()
    return jsonify(
        {
            "saved": True,
            "gemini_configured": bool(key),
            "gemini_key_masked": _mask_key(key),
            "gemini_model": os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
        }
    )


@app.route("/api/demo-track", methods=["GET"])
def demo_track():
    """Serve a built-in stereo demo track so users can test every feature immediately."""
    demo_file = JOBS_DIR / "demo" / "AI_Studio_Demo_110BPM.mp3"
    if not demo_file.exists():
        audio_engine.generate_demo_track(demo_file)
    return send_file(demo_file, mimetype="audio/mpeg", download_name="AI_Studio_Demo_110BPM.mp3")


@app.route("/api/lyrics", methods=["POST", "OPTIONS"])
def api_lyrics():
    """Generate original song lyrics in any language via Gemini."""
    if request.method == "OPTIONS":
        return ("", 204)

    data = request.get_json(silent=True) or {}
    theme = str(data.get("theme", "")).strip()
    language = str(data.get("language", "Hindi")).strip() or "Hindi"
    mood = str(data.get("mood", "Emotional & Melodic")).strip() or "Emotional & Melodic"
    genre = str(data.get("genre", "Modern Pop")).strip() or "Modern Pop"
    include_romanized = bool(data.get("include_romanized", False))

    if not theme:
        return jsonify({"detail": "Please enter a song theme or prompt."}), 400
    if len(theme) > 800:
        return jsonify({"detail": "Theme is too long (max 800 characters)."}), 400

    try:
        result = gemini_client.generate_lyrics(
            theme=theme,
            language=language,
            mood=mood,
            genre=genre,
            include_romanized=include_romanized,
            api_key=_req_gemini_key(),
            model=_req_gemini_model(),
        )
        return jsonify(result)
    except ValueError as exc:
        return jsonify({"detail": str(exc)}), 503
    except Exception as exc:
        return jsonify({"detail": f"Gemini error: {exc}"}), 502


@app.route("/api/translate-lyrics", methods=["POST", "OPTIONS"])
def api_translate_lyrics():
    """Translate or phonetically transliterate lyrics into any target language."""
    if request.method == "OPTIONS":
        return ("", 204)

    data = request.get_json(silent=True) or {}
    lyrics = str(data.get("lyrics", "")).strip()
    target_language = str(data.get("target_language", "English")).strip() or "English"
    mode = "transliterate" if data.get("mode") == "transliterate" else "translate"

    if not lyrics:
        return jsonify({"detail": "Paste or generate lyrics first."}), 400

    try:
        result = gemini_client.transform_lyrics(
            lyrics=lyrics,
            target_language=target_language,
            mode=mode,
            api_key=_req_gemini_key(),
            model=_req_gemini_model(),
        )
        return jsonify(result)
    except ValueError as exc:
        return jsonify({"detail": str(exc)}), 503
    except Exception as exc:
        return jsonify({"detail": f"Gemini error: {exc}"}), 502


@app.route("/api/ai-remix", methods=["POST", "OPTIONS"])
def api_ai_remix():
    """Generate studio remix DSP settings from a natural-language prompt via Gemini."""
    if request.method == "OPTIONS":
        return ("", 204)

    data = request.get_json(silent=True) or {}
    vibe = str(data.get("prompt", "")).strip()
    if not vibe:
        return jsonify({"detail": "Describe the remix vibe first."}), 400
    if len(vibe) > 500:
        return jsonify({"detail": "Prompt is too long (max 500 characters)."}), 400

    try:
        return jsonify(gemini_client.ai_remix_settings(vibe, api_key=_req_gemini_key(), model=_req_gemini_model()))
    except ValueError as exc:
        return jsonify({"detail": str(exc)}), 503
    except Exception as exc:
        return jsonify({"detail": f"Gemini error: {exc}"}), 502


@app.route("/api/test-gemini", methods=["POST", "OPTIONS"])
def api_test_gemini():
    """Test whether the configured Gemini API key works."""
    if request.method == "OPTIONS":
        return ("", 204)
    try:
        model = _req_gemini_model()
        reply = gemini_client.test_connection(api_key=_req_gemini_key(), model=model)
        return jsonify({"ok": True, "reply": reply, "model": model})
    except ValueError as exc:
        return jsonify({"detail": str(exc)}), 503
    except Exception as exc:
        return jsonify({"detail": f"Gemini test failed: {exc}"}), 502


def _write_job_status(job_dir: Path, payload: dict[str, Any]) -> None:
    """Persist background job progress/result atomically as JSON."""
    tmp_file = job_dir / "status.tmp.json"
    final_file = job_dir / "status.json"
    tmp_file.write_text(json.dumps(payload), encoding="utf-8")
    tmp_file.replace(final_file)


def _select_and_separate(
    input_path: Path,
    job_dir: Path,
    mode: str,
    out_format: str,
    strength: float,
    preserve_bass: bool,
) -> tuple[dict[str, Path], str]:
    """Run the selected vocal separation engine (MDX-Net neural, Demucs, or streaming spectral)."""
    if mode in ("auto", "mdx") and audio_engine.has_mdx():
        return audio_engine.separate_vocals_mdx(input_path, job_dir, out_format=out_format), "mdx-neural"
    if mode == "demucs" and audio_engine.has_demucs():
        return audio_engine.separate_vocals_demucs(input_path, job_dir, out_format=out_format), "demucs"
    return (
        audio_engine.separate_vocals_spectral(
            input_path,
            job_dir,
            strength=strength,
            preserve_bass=preserve_bass,
            out_format=out_format,
        ),
        "studio-spectral",
    )


def _build_stems_payload(job_dir: Path, stems: dict[str, Path], used_mode: str, out_format: str) -> dict[str, Any]:
    """Construct standard JSON response for separated stems."""
    job_id = job_dir.name
    return {
        "success": True,
        "job_id": job_id,
        "mode": used_mode,
        "format": out_format,
        "duration": round(audio_engine.probe_duration(stems["instrumental"]), 2),
        "instrumental_url": f"/api/jobs/{job_id}/{stems['instrumental'].name}",
        "vocals_url": f"/api/jobs/{job_id}/{stems['vocals'].name}",
        "zip_url": f"/api/jobs/{job_id}/{stems['zip'].name}",
    }


def _execute_auto_karaoke(
    input_path: Path,
    job_dir: Path,
    mode: str,
    out_format: str,
    strength: float,
    preserve_bass: bool,
    active_key: str,
    active_model: str,
    update_status: bool = False,
) -> dict[str, Any]:
    """Separate vocals and transcribe synced same-language lyrics via Gemini."""
    if update_status:
        _write_job_status(job_dir, {"status": "processing", "message": "Removing vocals from audio..."})

    stems, used_mode = _select_and_separate(input_path, job_dir, mode, out_format, strength, preserve_bass)
    payload = _build_stems_payload(job_dir, stems, used_mode, out_format)
    duration = payload["duration"]

    lyrics_status = "ok"
    lyrics_note = ""
    detected_language = ""
    detected_title = ""
    lines: list[dict[str, Any]] = []
    lrc_text = ""

    if not active_key:
        lyrics_status = "no_key"
        lyrics_note = "Vocals removed! Add your free Gemini API key in Settings to auto-transcribe lyrics in the song's language."
    else:
        if update_status:
            _write_job_status(job_dir, {"status": "processing", "message": "Listening to song & syncing lyrics..."})
        try:
            ai_clip = job_dir / "ai_clip.mp3"
            audio_engine.prepare_ai_audio_clip(input_path, ai_clip)
            tr = gemini_client.transcribe_song_lyrics(
                ai_clip, duration=duration, api_key=active_key, model=active_model
            )
            detected_language = tr.get("language", "")
            detected_title = tr.get("title", "")
            lines = tr.get("lines") or []
            lrc_text = tr.get("lrc_text", "")
            if not lines:
                lyrics_status = "no_vocals"
                lyrics_note = "Vocals removed, and no sung lyrics were detected (instrumental track)."
            else:
                lyrics_note = f"Auto-detected {detected_language} and synced {len(lines)} lyric lines!"
        except Exception as exc:
            lyrics_status = "error"
            lyrics_note = f"Vocals removed, but auto-lyrics failed: {exc}"

    payload.update(
        {
            "lyrics_status": lyrics_status,
            "lyrics_note": lyrics_note,
            "language": detected_language,
            "title": detected_title,
            "lines": lines,
            "lrc_text": lrc_text,
        }
    )
    return payload


@app.route("/api/job-status/<job_id>", methods=["GET"])
def api_job_status(job_id: str):
    """Poll background separation or auto-karaoke job progress."""
    if not re.fullmatch(r"[a-zA-Z0-9_-]{4,32}", job_id):
        return jsonify({"detail": "Invalid job ID."}), 400
    status_file = (JOBS_DIR / job_id / "status.json").resolve()
    if not status_file.exists() or status_file.parent.parent != JOBS_DIR.resolve():
        return jsonify({"detail": "Job not found."}), 404
    return jsonify(json.loads(status_file.read_text(encoding="utf-8")))


@app.route("/api/separate", methods=["POST", "OPTIONS"])
def api_separate():
    """Separate vocals and instrumental for karaoke building."""
    if request.method == "OPTIONS":
        return ("", 204)

    try:
        job_dir, input_path = _save_upload("file")
    except ValueError as exc:
        return jsonify({"detail": str(exc)}), 400

    mode = str(request.form.get("mode", "auto")).lower()
    out_format = "wav" if str(request.form.get("format", "mp3")).lower() == "wav" else "mp3"
    strength = float(request.form.get("strength", 1.15))
    preserve_bass = str(request.form.get("preserve_bass", "true")).lower() != "false"
    response_type = str(request.form.get("response_type", "json")).lower()
    run_async = str(request.form.get("async", "0")) == "1"

    if run_async and response_type != "zip":
        _write_job_status(job_dir, {"status": "processing", "message": "Removing vocals..."})

        def _worker():
            try:
                stems, used_mode = _select_and_separate(input_path, job_dir, mode, out_format, strength, preserve_bass)
                _write_job_status(job_dir, {"status": "done", "result": _build_stems_payload(job_dir, stems, used_mode, out_format)})
            except Exception as exc:
                _write_job_status(job_dir, {"status": "error", "detail": f"Separation failed: {exc}"})

        threading.Thread(target=_worker, daemon=True).start()
        return jsonify({"status": "processing", "job_id": job_dir.name}), 202

    try:
        stems, used_mode = _select_and_separate(input_path, job_dir, mode, out_format, strength, preserve_bass)
        if response_type == "zip":
            return send_file(stems["zip"], mimetype="application/zip", as_attachment=True, download_name="AI_Music_Stems.zip")
        return jsonify(_build_stems_payload(job_dir, stems, used_mode, out_format))
    except Exception as exc:
        return jsonify({"detail": f"Separation failed: {exc}"}), 500


@app.route("/api/auto-karaoke", methods=["POST", "OPTIONS"])
def api_auto_karaoke():
    """One-click Karaoke: strongly remove vocals AND auto-transcribe synced lyrics in the song's language."""
    if request.method == "OPTIONS":
        return ("", 204)

    try:
        job_dir, input_path = _save_upload("file")
    except ValueError as exc:
        return jsonify({"detail": str(exc)}), 400

    out_format = "wav" if str(request.form.get("format", "mp3")).lower() == "wav" else "mp3"
    strength = float(request.form.get("strength", 1.15))
    preserve_bass = str(request.form.get("preserve_bass", "true")).lower() != "false"
    mode = str(request.form.get("mode", "auto")).lower()
    run_async = str(request.form.get("async", "0")) == "1"
    active_key = _req_gemini_key()
    active_model = _req_gemini_model()

    if run_async:
        _write_job_status(job_dir, {"status": "processing", "message": "Starting vocal removal & AI lyric sync..."})

        def _worker():
            try:
                result = _execute_auto_karaoke(
                    input_path, job_dir, mode, out_format, strength, preserve_bass, active_key, active_model, update_status=True
                )
                _write_job_status(job_dir, {"status": "done", "result": result})
            except Exception as exc:
                _write_job_status(job_dir, {"status": "error", "detail": f"Auto Karaoke failed: {exc}"})

        threading.Thread(target=_worker, daemon=True).start()
        return jsonify({"status": "processing", "job_id": job_dir.name}), 202

    try:
        return jsonify(
            _execute_auto_karaoke(input_path, job_dir, mode, out_format, strength, preserve_bass, active_key, active_model)
        )
    except Exception as exc:
        return jsonify({"detail": f"Auto Karaoke failed: {exc}"}), 500


@app.route("/api/remix", methods=["POST", "OPTIONS"])
def api_remix():
    """Render a studio-quality MP3 or WAV remix with all EQ/Tempo/Pitch/FX settings applied."""
    if request.method == "OPTIONS":
        return ("", 204)

    try:
        job_dir, input_path = _save_upload("file")
    except ValueError as exc:
        return jsonify({"detail": str(exc)}), 400

    raw_params = request.form.get("params", "{}")
    try:
        params: dict[str, Any] = json.loads(raw_params)
    except json.JSONDecodeError:
        return jsonify({"detail": "Invalid remix parameters JSON."}), 400

    out_fmt = "wav" if str(params.get("format", "mp3")).lower() == "wav" else "mp3"
    out_name = f"AI_Music_Studio_Remix.{out_fmt}"
    out_path = job_dir / out_name
    run_async = str(request.form.get("async", "0")) == "1"

    def _build_remix_payload():
        job_id = job_dir.name
        return {
            "success": True,
            "job_id": job_id,
            "filename": out_name,
            "download_url": f"/api/jobs/{job_id}/{out_name}",
        }

    if run_async:
        _write_job_status(job_dir, {"status": "processing", "message": f"Rendering {out_fmt.upper()} remix..."})

        def _worker():
            try:
                audio_engine.render_remix_ffmpeg(input_path, out_path, params)
                _write_job_status(job_dir, {"status": "done", "result": _build_remix_payload()})
            except Exception as exc:
                _write_job_status(job_dir, {"status": "error", "detail": f"Remix render failed: {exc}"})

        threading.Thread(target=_worker, daemon=True).start()
        return jsonify({"status": "processing", "job_id": job_dir.name}), 202

    try:
        audio_engine.render_remix_ffmpeg(input_path, out_path, params)
        return jsonify(_build_remix_payload())
    except Exception as exc:
        return jsonify({"detail": f"Remix render failed: {exc}"}), 500


@app.route("/api/karaoke-video", methods=["POST", "OPTIONS"])
def api_karaoke_video():
    """Render an MP4 karaoke video with synced lyrics (any language) and spectrum visualizer."""
    if request.method == "OPTIONS":
        return ("", 204)

    try:
        job_dir, input_path = _save_upload("file")
    except ValueError as exc:
        return jsonify({"detail": str(exc)}), 400

    title = str(request.form.get("title", "AI Music Studio Karaoke")).strip() or "AI Music Studio Karaoke"
    raw_lines = request.form.get("lines", "[]")
    try:
        lines = json.loads(raw_lines)
        if not isinstance(lines, list):
            raise ValueError("lines must be a list")
    except Exception:
        return jsonify({"detail": "Invalid synced lyrics JSON."}), 400

    out_name = "AI_Karaoke_Video.mp4"
    out_path = job_dir / out_name
    run_async = str(request.form.get("async", "0")) == "1"

    def _build_video_payload():
        job_id = job_dir.name
        return {
            "success": True,
            "job_id": job_id,
            "filename": out_name,
            "download_url": f"/api/jobs/{job_id}/{out_name}",
        }

    if run_async:
        _write_job_status(job_dir, {"status": "processing", "message": "Rendering MP4 karaoke video..."})

        def _worker():
            try:
                audio_engine.render_karaoke_video(input_path, lines, title, out_path)
                _write_job_status(job_dir, {"status": "done", "result": _build_video_payload()})
            except Exception as exc:
                _write_job_status(job_dir, {"status": "error", "detail": f"Karaoke video render failed: {exc}"})

        threading.Thread(target=_worker, daemon=True).start()
        return jsonify({"status": "processing", "job_id": job_dir.name}), 202

    try:
        audio_engine.render_karaoke_video(input_path, lines, title, out_path)
        return jsonify(_build_video_payload())
    except Exception as exc:
        return jsonify({"detail": f"Karaoke video render failed: {exc}"}), 500


@app.route("/api/jobs/<job_id>/<filename>", methods=["GET"])
def serve_job_file(job_id: str, filename: str):
    """Safely serve or download a generated file from a job directory."""
    if not re.fullmatch(r"[a-zA-Z0-9_-]{4,32}", job_id):
        return jsonify({"detail": "Invalid job ID."}), 400
    safe_name = secure_filename(filename)
    if not safe_name:
        return jsonify({"detail": "Invalid filename."}), 400

    target = (JOBS_DIR / job_id / safe_name).resolve()
    if not target.exists() or target.parent.parent != JOBS_DIR.resolve():
        return jsonify({"detail": "File not found."}), 404

    as_download = request.args.get("download", "0") == "1"
    mime = MIME_BY_EXT.get(target.suffix.lower())
    return send_file(target, mimetype=mime, as_attachment=as_download, download_name=safe_name)


if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "5000"))
    cert_path = os.getenv("SSL_CERT", "").strip()
    key_path = os.getenv("SSL_KEY", "").strip()
    ssl_ctx = (cert_path, key_path) if cert_path and key_path and Path(cert_path).exists() and Path(key_path).exists() else None
    scheme = "https" if ssl_ctx else "http"
    print(f"\n  AI Music Studio running on {scheme}://localhost:{port}")
    lan = _get_lan_ip()
    if lan:
        print(f"  Open on mobile (same Wi-Fi): {scheme}://{lan}:{port}")
    app.run(host=host, port=port, debug=False, threaded=True, ssl_context=ssl_ctx)
