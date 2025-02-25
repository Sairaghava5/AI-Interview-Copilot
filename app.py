import gradio as gr
import whisper
import sounddevice as sd
import numpy as np
import openai
import os
import cv2
import pytesseract
import mss
import pygetwindow as gw
from transformers import pipeline

# 🔹 Load Whisper AI for Speech-to-Text
whisper_model = whisper.load_model("base")

# 🔹 Load AI Model (Flan-T5 for Free Users)
generator = pipeline("text2text-generation", model="google/flan-t5-small", device="cpu")

# 🔹 OpenAI API Key for GPT-4
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# ----------------------- 1️⃣ SYSTEM AUDIO CAPTURE ------------------------

def record_system_audio(duration=10, samplerate=44100):
    """Capture system audio for real-time transcription."""
    print("🎤 Recording system audio...")
    recording = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=2, dtype=np.int16)
    sd.wait()
    return recording

def transcribe_audio_from_system():
    """Record system audio and transcribe it using Whisper AI."""
    audio_data = record_system_audio(duration=10)  # Adjust duration as needed
    result = whisper_model.transcribe(audio_data)
    return result["text"]

def transcribe_audio(audio_file):
    """Converts spoken questions into text using Whisper AI."""
    result = whisper_model.transcribe(audio_file)
    return result["text"]

# ----------------------- 2️⃣ SCREEN CAPTURE & OCR ------------------------

def capture_screen():
    """Capture the interview screen (Zoom, Teams, Google Meet)."""
    with mss.mss() as sct:
        monitor = sct.monitors[1]  # Capture primary screen
        screenshot = sct.grab(monitor)
        img = np.array(screenshot)
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)  # Convert to OpenCV format
        return img

def extract_text_from_screen():
    """Capture screen and extract text using OCR (Tesseract)."""
    img = capture_screen()
    text = pytesseract.image_to_string(img)  # Convert image to text
    return text.strip()

# ----------------------- 3️⃣ AI-POWERED RESPONSE GENERATION ------------------------

def generate_answer(question, tone="Formal"):
    """Generates an AI-powered interview answer."""
    prompt = f"Provide a {tone} professional answer to this interview question: {question}"
    response = generator(prompt, max_length=100, num_return_sequences=1)
    return response[0]['generated_text']

def generate_gpt4_answer(question, tone="Formal"):
    """Generates an answer using GPT-4 (if API key is provided)."""
    if not OPENAI_API_KEY:
        return "⚠️ GPT-4 API key is missing! Please add your OpenAI key in Hugging Face Secrets."

    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=[
            {"role": "system", "content": f"You are an AI answering interview questions in a {tone} tone."},
            {"role": "user", "content": question}
        ],
        max_tokens=150
    )
    return response["choices"][0]["message"]["content"]

# ----------------------- 4️⃣ MAIN INTERVIEW PROCESS FUNCTION ------------------------

def process_interview(audio_source, screen_capture, tone, use_gpt4):
    """Processes the interview input and generates AI responses."""
    
    if audio_source == "System Audio":
        question = transcribe_audio_from_system()
    else:
        question = transcribe_audio()  # Uses microphone
    
    if screen_capture:
        screen_text = extract_text_from_screen()
        question += f"\n[Screen Text]: {screen_text}"

    if use_gpt4:
        answer = generate_gpt4_answer(question, tone)
    else:
        answer = generate_answer(question, tone)
    
    return question, answer

# ----------------------- 5️⃣ GRADIO UI ------------------------

with gr.Blocks() as iface:
    gr.Markdown("# 🎤 AI Interview Copilot with System Audio & Screen Capture")

    with gr.Row():
        audio_source = gr.Radio(["Microphone Only", "System Audio"], label="🎙️ Select Audio Source", value="Microphone Only")
        screen_capture = gr.Checkbox(label="📺 Capture Interview Screen", value=False)
        use_gpt4 = gr.Checkbox(label="🤖 Use GPT-4 for Answers (Requires API Key)", value=False)
        tone_selection = gr.Dropdown(["Formal", "Casual", "Technical"], label="🗣️ Select Tone", value="Formal")

    question_output = gr.Textbox(label="📝 Transcribed Question")
    answer_output = gr.Textbox(label="💡 AI-Generated Answer")

    submit_button = gr.Button("🎯 Get AI Answer")
    submit_button.click(process_interview, inputs=[audio_source, screen_capture, tone_selection, use_gpt4], outputs=[question_output, answer_output])

iface.launch()
