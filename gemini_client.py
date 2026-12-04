"""Google Gemini REST client for any-language AI lyrics and karaoke transliteration."""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


DEFAULT_MODELS = ("gemini-3.8-flash", "gemini-3.5-flash", "gemini-2.5-flash")


def _call_gemini_parts(
    parts: list[dict[str, Any]],
    api_key: str,
    model: str | None = None,
    max_tokens: int = 2048,
    timeout: int = 90,
) -> str:
    """Call Google Gemini generateContent REST API with arbitrary content parts."""
    models_to_try = [model] if model else []
    for candidate in DEFAULT_MODELS:
        if candidate not in models_to_try:
            models_to_try.append(candidate)

    last_error = "Gemini request failed."
    payload = json.dumps(
        {
            "contents": [{"parts": parts}],
            "generationConfig": {"temperature": 0.65, "maxOutputTokens": max_tokens},
        }
    ).encode("utf-8")

    for mdl in models_to_try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent?key={api_key}"
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            candidates = data.get("candidates") or []
            if not candidates:
                last_error = "Gemini returned an empty response."
                continue
            out_parts = candidates[0].get("content", {}).get("parts", [])
            text = "".join(part.get("text", "") for part in out_parts if not part.get("thought")).strip()
            if not text:
                text = "".join(part.get("text", "") for part in out_parts).strip()
            if text:
                return text
            last_error = "Gemini returned empty text."
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            try:
                err_msg = json.loads(body).get("error", {}).get("message", body)
            except Exception:
                err_msg = body
            last_error = f"HTTP {exc.code}: {err_msg[:300]}"
            if exc.code in (400, 401, 403):
                # Auth or invalid key won't succeed on another model
                break
        except Exception as exc:
            last_error = str(exc)

    raise RuntimeError(last_error)


def _call_gemini(prompt: str, api_key: str, model: str | None = None) -> str:
    """Call Google Gemini generateContent REST API with a text prompt."""
    return _call_gemini_parts([{"text": prompt}], api_key, model=model)


def generate_lyrics(
    theme: str,
    language: str = "Hindi",
    mood: str = "Emotional & Melodic",
    genre: str = "Modern Pop / Indie",
    include_romanized: bool = False,
    api_key: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Generate original song lyrics in any language with optional karaoke romanization."""
    key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if not key:
        raise ValueError("GEMINI_API_KEY is not configured. Add your free Gemini key in Settings.")

    roman_instruction = (
        "- After each non-Latin line, include a Romanized / phonetic pronunciation line in parentheses so anyone can sing along."
        if include_romanized
        else "- Write cleanly in the requested language and script."
    )

    prompt = f"""You are a master songwriter and karaoke lyricist.
Write completely original, singable song lyrics.

Target Language: {language}
Theme / Prompt: {theme}
Mood: {mood}
Musical Genre: {genre}

Requirements:
- Start with: Title: <Song Title>
- Second line: Suggested BPM: <number> | Key: <musical key>
- Include clear section tags: [Verse 1], [Chorus], [Verse 2], [Bridge], [Outro]
- Keep lines rhythmic and natural to sing in karaoke (6 to 12 words per line).
{roman_instruction}
- Do not copy existing copyrighted songs or artists.
"""
    text = _call_gemini(prompt, key, model=model or os.getenv("GEMINI_MODEL") or None)
    return {
        "success": True,
        "provider": "Google Gemini",
        "language": language,
        "lyrics": text,
    }


def transform_lyrics(
    lyrics: str,
    target_language: str,
    mode: str = "translate",
    api_key: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Translate or phonetically transliterate lyrics into any language for karaoke singing."""
    key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if not key:
        raise ValueError("GEMINI_API_KEY is not configured. Add your free Gemini key in Settings.")

    if mode == "transliterate":
        task_desc = (
            f"Convert/transliterate these lyrics phonetically so a singer reading {target_language} "
            "can pronounce the original words accurately while singing karaoke. Keep the exact line breaks and any [mm:ss.xx] timestamps intact."
        )
    else:
        task_desc = (
            f"Translate these song lyrics poetically and singably into {target_language}. "
            "Preserve the rhythm, emotion, line breaks, and any [mm:ss.xx] timestamps intact."
        )

    prompt = f"""{task_desc}

Lyrics:
{lyrics}
"""
    text = _call_gemini(prompt, key, model=model or os.getenv("GEMINI_MODEL") or None)
    return {
        "success": True,
        "provider": "Google Gemini",
        "language": target_language,
        "mode": mode,
        "lyrics": text,
    }


def _clamp(val: Any, low: float, high: float, default: float) -> float:
    """Safely convert and clamp numeric values."""
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, num))


def ai_remix_settings(
    vibe_prompt: str,
    api_key: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Ask Gemini AI to design studio remix DSP settings from a natural-language prompt."""
    key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if not key:
        raise ValueError("GEMINI_API_KEY is not configured. Add your free Gemini key in Settings.")

    prompt = f"""You are an expert music producer and remix engineer.
Translate this remix request (which may be in any language) into exact studio DSP settings.
Return ONLY valid JSON with these exact keys and ranges (no extra text or markdown):
{{
  "bass_db": number between -12 and 12,
  "mid_db": number between -12 and 12,
  "treble_db": number between -12 and 12,
  "tempo": number between 0.65 and 1.45,
  "pitch_semitones": integer between -6 and 6,
  "preserve_pitch": boolean (false for slowed+reverb or nightcore vinyl feel, true otherwise),
  "vocal_cut": number between 0 and 100 (90-100 if user asks for karaoke/instrumental, 0 otherwise),
  "reverb": number between 0 and 100,
  "echo": number between 0 and 60,
  "stereo_width": number between 0 and 100 (75-100 for 8D spatial),
  "beat_style": one of "off", "club", "lofi", "trap", "desi",
  "beat_bpm": integer between 70 and 150,
  "explanation": "1 short sentence explaining the remix sound"
}}

User remix request: {vibe_prompt}
"""
    raw = _call_gemini(prompt, key, model=model or os.getenv("GEMINI_MODEL") or None)
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.endswith("```"):
            cleaned = cleaned.rsplit("```", 1)[0]
    data = json.loads(cleaned.strip())

    beat_style = str(data.get("beat_style", "off")).lower()
    if beat_style not in ("off", "club", "lofi", "trap", "desi"):
        beat_style = "off"

    return {
        "success": True,
        "provider": "Google Gemini",
        "settings": {
            "bass_db": round(_clamp(data.get("bass_db"), -12, 12, 0), 1),
            "mid_db": round(_clamp(data.get("mid_db"), -12, 12, 0), 1),
            "treble_db": round(_clamp(data.get("treble_db"), -12, 12, 0), 1),
            "tempo": round(_clamp(data.get("tempo"), 0.65, 1.45, 1.0), 2),
            "pitch_semitones": int(round(_clamp(data.get("pitch_semitones"), -6, 6, 0))),
            "preserve_pitch": bool(data.get("preserve_pitch", True)),
            "vocal_cut": int(round(_clamp(data.get("vocal_cut"), 0, 100, 0))),
            "reverb": int(round(_clamp(data.get("reverb"), 0, 100, 10))),
            "echo": int(round(_clamp(data.get("echo"), 0, 60, 0))),
            "stereo_width": int(round(_clamp(data.get("stereo_width"), 0, 100, 0))),
            "beat_style": beat_style,
            "beat_bpm": int(round(_clamp(data.get("beat_bpm"), 70, 150, 110))),
        },
        "explanation": str(data.get("explanation", "AI remix preset applied.")),
    }


def test_connection(api_key: str | None = None, model: str | None = None) -> str:
    """Verify the configured Gemini API key with a minimal request."""
    key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if not key:
        raise ValueError("GEMINI_API_KEY is not set.")
    return _call_gemini("Reply with just: OK", key, model=model or os.getenv("GEMINI_MODEL") or None)


def _strip_json_fences(raw: str) -> str:
    """Remove optional markdown code fences from an LLM JSON response."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.endswith("```"):
            cleaned = cleaned.rsplit("```", 1)[0]
    return cleaned.strip()


def _format_lrc_timestamp(sec: float) -> str:
    """Format seconds into [mm:ss.xx] LRC tag."""
    s = max(0.0, float(sec))
    m = int(s // 60)
    rem = s % 60
    return f"[{m:02d}:{rem:05.2f}]"


def transcribe_song_lyrics(
    audio_mp3_path: str | Path,
    duration: float = 0.0,
    api_key: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Listen to a song via Gemini multimodal audio and extract synced lyrics in its original language."""
    key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if not key:
        raise ValueError("GEMINI_API_KEY is not configured. Add your free Gemini key in Settings.")

    audio_bytes = Path(audio_mp3_path).read_bytes()
    b64_audio = base64.b64encode(audio_bytes).decode("ascii")

    prompt = """Listen carefully to the entire audio track from start to end.
1. Detect the exact language(s) sung in the song (e.g. Hindi, Marathi, Punjabi, English, Tamil, Telugu, Spanish, Korean, Arabic, Hinglish, etc.).
2. Transcribe EVERY sung line accurately in the EXACT SAME language and script as the vocals (if mixed like Hindi+English, use natural native/Hinglish script matching the song).
3. Split lines into short, singable karaoke phrases (4 to 9 words per line) with accurate start timestamps in seconds so scrolling lyrics stay synchronized with the singer throughout the whole song.
4. If the track is purely instrumental with no vocals, return an empty lines list [].

Return ONLY valid JSON with these exact keys (no markdown, no extra text):
{
  "language": "Detected language name",
  "title": "Short song title or mood",
  "has_vocals": true,
  "lines": [
    {"time": 1.5, "text": "First sung line in the song's language"},
    {"time": 5.2, "text": "Second sung line"}
  ]
}"""

    raw = _call_gemini_parts(
        [
            {"inline_data": {"mime_type": "audio/mp3", "data": b64_audio}},
            {"text": prompt},
        ],
        key,
        model=model or os.getenv("GEMINI_MODEL") or None,
        max_tokens=8192,
        timeout=120,
    )

    data = json.loads(_strip_json_fences(raw))
    raw_lines = data.get("lines") or []
    clean_lines: list[dict[str, Any]] = []
    max_t = duration if duration > 1.0 else 3600.0
    for item in raw_lines:
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        t_val = round(_clamp(item.get("time"), 0.0, max_t, 0.0), 2)
        clean_lines.append({"time": t_val, "text": text})

    # Ensure strictly non-decreasing timestamps if any lines collapsed to 0
    if len(clean_lines) > 1 and all(line["time"] == 0.0 for line in clean_lines) and duration > 2.0:
        step = max(1.0, (duration - 1.5) / len(clean_lines))
        for idx, line in enumerate(clean_lines):
            line["time"] = round(0.8 + idx * step, 2)

    lrc_text = "\n".join(f"{_format_lrc_timestamp(item['time'])} {item['text']}" for item in clean_lines)
    return {
        "success": True,
        "language": str(data.get("language", "Detected")),
        "title": str(data.get("title", "AI Music Studio Karaoke")),
        "has_vocals": bool(data.get("has_vocals", bool(clean_lines))),
        "lines": clean_lines,
        "lrc_text": lrc_text,
    }
