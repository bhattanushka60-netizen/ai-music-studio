# AI Music Studio

A zero-overhead, full-featured local & mobile-ready AI Music Studio for **remixing songs**, **building karaoke tracks & MP4 karaoke videos**, and **generating/translating lyrics in any language**.

## Quick Start (Windows)

Double-click `run_studio.bat`, or run:

```powershell
"C:\Users\Anushka Bhatt\AppData\Local\Programs\Python\Python314\python.exe" app.py
```

Then open **http://localhost:5000** (or open the LAN URL printed in the terminal on your phone's Chrome browser on the same Wi-Fi).

## Features

- **Remix Deck**: Real-time Web Audio 3-band EQ, Tempo, Pitch (`Preserve Pitch` toggle), Reverb, Echo, 8D Spatial Pan, Live Vocal Cut, built-in Drum Beat Layer (`Club`, `Lo-Fi`, `Trap`, `Desi`), spectrum visualizer, live recording, and **FFmpeg 320kbps MP3 / WAV export**.
- **Karaoke & Stems**: Bass-preserving STFT spectral vocal separation (`instrumental` + `vocals` + `AI_Music_Stems.zip`), one-click stem loading into the deck, live sing-along microphone with reverb, and **Full-Screen Karaoke Stage Mode**.
- **Any-Language AI Lyrics & Sync**: Generate original lyrics or translate/phonetically transliterate existing lyrics in **any language** via Google Gemini Free Tier (`Settings & Mobile` tab), tap-to-sync (`Space`) or auto-sync timestamps, export `.lrc` / `.srt`, and render **720p HD `.mp4` Karaoke Videos** with live spectrum bars.
- **Render Cloud Files**: Fixed `render_backend/` (`python-multipart==0.0.20`, `Dockerfile`, `main.py`) if you also want to update your Render deployment.
