import os

import cv2
import gradio as gr
import mss
import numpy as np
import openai
import pytesseract
import whisper
from PIL import Image
from transformers import pipeline

whisper_model = None
generator = None

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if OPENAI_API_KEY:
    openai.api_key = OPENAI_API_KEY


# ----------------------- Audio + OCR helpers -----------------------

def transcribe_audio(audio_path: str | None) -> str:
    """Convert uploaded/mic audio into text with Whisper."""
    global whisper_model
    if not audio_path:
        return ""
    if whisper_model is None:
        whisper_model = whisper.load_model("base")
    result = whisper_model.transcribe(audio_path)
    return result.get("text", "").strip()


def capture_screen_to_image() -> Image.Image:
    """Capture primary monitor and return as PIL image."""
    with mss.mss() as sct:
        monitor = sct.monitors[1]
        screenshot = sct.grab(monitor)
        frame = np.array(screenshot)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
        return Image.fromarray(frame)


def extract_text_from_image(image: Image.Image | None) -> str:
    """Extract OCR text from a provided PIL image."""
    if image is None:
        return ""
    text = pytesseract.image_to_string(image)
    return text.strip()


# ----------------------- Answer generation -----------------------

def generate_answer(question: str, tone: str = "Formal") -> str:
    """Generate answer with local Flan-T5 model."""
    global generator
    if generator is None:
        generator = pipeline("text2text-generation", model="google/flan-t5-small", device="cpu")

    prompt = (
        f"You are an interview assistant. Give a concise, {tone.lower()} answer "
        f"to this interview question: {question}"
    )
    response = generator(prompt, max_length=160, num_return_sequences=1)
    return response[0]["generated_text"].strip()


def generate_gpt4_answer(question: str, tone: str = "Formal") -> str:
    """Generate answer with OpenAI when API key is available."""
    if not OPENAI_API_KEY:
        return "⚠️ OPENAI_API_KEY is not set. Falling back to local model is recommended."

    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=[
            {
                "role": "system",
                "content": f"You are an interview coach. Answer in a {tone.lower()} tone.",
            },
            {"role": "user", "content": question},
        ],
        max_tokens=220,
    )
    return response["choices"][0]["message"]["content"].strip()


# ----------------------- Main workflow -----------------------

def process_interview(
    audio_input: str | None,
    use_live_screen_capture: bool,
    uploaded_screenshot: Image.Image | None,
    tone: str,
    use_gpt4: bool,
):
    """Transcribe question and generate an interview answer."""
    question = transcribe_audio(audio_input)

    screen_image = None
    if use_live_screen_capture:
        try:
            screen_image = capture_screen_to_image()
        except Exception:
            screen_image = None
    elif uploaded_screenshot is not None:
        screen_image = uploaded_screenshot

    screen_text = extract_text_from_image(screen_image)

    combined_question = question
    if screen_text:
        combined_question = (combined_question + "\n\n[Extracted screen text]\n" + screen_text).strip()

    if not combined_question:
        return "", "Please provide microphone audio or a screenshot with readable text."

    if use_gpt4:
        answer = generate_gpt4_answer(combined_question, tone)
    else:
        answer = generate_answer(combined_question, tone)

    return combined_question, answer


# ----------------------- Gradio UI -----------------------
with gr.Blocks() as iface:
    gr.Markdown("# 🎤 AI Interview Copilot")
    gr.Markdown(
        "Transcribe interview questions from audio, optionally read on-screen text via OCR, and generate polished answers."
    )

    with gr.Row():
        audio_input = gr.Audio(
            sources=["microphone", "upload"],
            type="filepath",
            label="🎙️ Question Audio (record or upload)",
        )
        uploaded_screenshot = gr.Image(type="pil", label="🖼️ Optional Screenshot")

    with gr.Row():
        use_live_screen_capture = gr.Checkbox(
            label="📺 Capture primary display directly (works in local desktop only)",
            value=False,
        )
        use_gpt4 = gr.Checkbox(
            label="🤖 Use GPT-4 (requires OPENAI_API_KEY)",
            value=False,
        )
        tone_selection = gr.Dropdown(
            ["Formal", "Casual", "Technical"],
            label="🗣️ Response Tone",
            value="Formal",
        )

    question_output = gr.Textbox(label="📝 Parsed Question", lines=6)
    answer_output = gr.Textbox(label="💡 Suggested Answer", lines=8)

    submit_button = gr.Button("🎯 Generate Answer")
    submit_button.click(
        process_interview,
        inputs=[
            audio_input,
            use_live_screen_capture,
            uploaded_screenshot,
            tone_selection,
            use_gpt4,
        ],
        outputs=[question_output, answer_output],
    )

iface.launch()
