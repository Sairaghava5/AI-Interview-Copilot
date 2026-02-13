---
title: AI Interview Copilot
emoji: 💻
colorFrom: green
colorTo: yellow
sdk: gradio
sdk_version: 5.17.1
app_file: app.py
pinned: false
short_description: Tackle your interview with ease.
---

## AI Interview Copilot

This app helps you generate interview responses quickly by combining:

- **Speech-to-text** using Whisper (record with microphone or upload audio).
- **OCR** from a screenshot (uploaded image or optional direct desktop capture).
- **Answer generation** with either:
  - local **Flan-T5** (default), or
  - **GPT-4** when `OPENAI_API_KEY` is configured.

## How to run locally

```bash
pip install -r requirements.txt
python app.py
```

Then open the local Gradio URL in your browser.

## Notes

- GPT-4 mode requires an `OPENAI_API_KEY` environment variable.
- Live screen capture (`mss`) works best in local desktop environments.
- On headless hosts (like many cloud runtimes), upload screenshots instead.
