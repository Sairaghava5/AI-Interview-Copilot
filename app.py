print("🔍 Testing AI Model...")
from transformers import pipeline

generator = pipeline("text-generation", model="facebook/opt-1.3b", device="cpu")

test_question = "Tell me about yourself."
test_answer = generator(test_question, max_length=100, num_return_sequences=1)
print(f"📝 Sample Answer: {test_answer}")

import whisper
import random
from transformers import pipeline
import gradio as gr

# Load Whisper AI for Speech-to-Text
whisper_model = whisper.load_model("base")

def transcribe_audio(audio_file):
    """
    Converts spoken questions into text using Whisper AI.

    Parameters:
        audio_file (str): Path to the recorded audio file.

    Returns:
        str: Transcribed text of the interview question.
    """
    result = whisper_model.transcribe(audio_file)
    return result["text"]

# Load AI Model for Generating Answers
generator = pipeline("text-generation", model="google/flan-t5-small", device="cpu")

def generate_answer(question, tone="Formal"):
    """
    Generates a structured, professional answer to an interview question.

    Parameters:
        question (str): The interview question in text format.
        tone (str): The desired response tone ("Formal", "Casual", "Technical").

    Returns:
        str: AI-generated professional answer.
    """
    prompt = f"Provide a {tone} professional answer to this interview question: {question}"
    
    # Generate response using AI model
    response = generator(prompt, max_length=100, num_return_sequences=1)
    
    return response[0]['generated_text']

# Confidence Score Function
def rate_answer(answer):
    """
    Rates the quality of an AI-generated interview answer on a scale of 1-10.

    Parameters:
        answer (str): AI-generated answer.

    Returns:
        str: Confidence rating for the answer.
    """
    rating_prompt = f"Rate the following interview answer from 1-10 based on clarity and relevance: {answer}"
    rating = generator(rating_prompt, max_length=10)
    return rating[0]['generated_text']

# Mock Interview Mode (AI Asks Random Questions)
def ask_interview_question():
    """
    Provides a random interview question for mock interview mode.

    Returns:
        str: Random interview question.
    """
    questions = [
        "Tell me about yourself.",
        "What are your greatest strengths?",
        "What is your biggest weakness?",
        "Where do you see yourself in 5 years?",
        "Why do you want to work for this company?",
        "Can you describe a challenging situation and how you handled it?",
        "What do you know about our company?",
        "How do you handle pressure in a work environment?",
        "Why should we hire you?",
        "What are your salary expectations?"
    ]
    return random.choice(questions)

# Main Function: Converts Speech to Text, Generates Answer, and Rates Confidence
def interview_ai(audio_file, tone="Formal"):
    """
    AI-powered Interview Copilot: Converts speech to text & generates answers with a confidence rating.

    Parameters:
        audio_file (str): Path to the recorded audio file.
        tone (str): Selected response tone ("Formal", "Casual", "Technical").

    Returns:
        tuple: Transcribed question, AI-generated answer, confidence rating.
    """
    
    # Step 1: Convert spoken question to text
    question = transcribe_audio(audio_file)
    
    # Step 2: Generate an AI-based interview answer
    answer = generate_answer(question, tone)
    
    # Step 3: Rate the confidence of the generated answer
    confidence_score = rate_answer(answer)
    
    return question, answer, confidence_score  # Display question, AI answer, and confidence rating

# Create Gradio Web UI
import gradio as gr

with gr.Blocks() as iface:
    gr.Markdown("# 🎤 AI Interview Copilot")
    gr.Markdown("### Speak into your microphone and get instant AI-generated answers for interview questions.")

    with gr.Row():  # Start a row layout
        audio_input = gr.Audio(sources="microphone", type="filepath", label="🎙️ Speak Your Question")
        tone_selection = gr.Dropdown(["Formal", "Casual", "Technical"], label="🗣️ Select Tone", value="Formal")  # ✅ Correct indentation

    question_output = gr.Textbox(label="📝 Transcribed Question")
    answer_output = gr.Textbox(label="💡 AI-Generated Answer")
    confidence_output = gr.Textbox(label="📊 Confidence Score")

    submit_button = gr.Button("🎯 Get AI Answer")
    submit_button.click(interview_ai, inputs=[audio_input, tone_selection], outputs=[question_output, answer_output, confidence_output])

    gr.Markdown("## 🎭 Mock Interview Mode")
    gr.Markdown("Click the button below to receive a random interview question.")

    mock_button = gr.Button("🎤 Ask Me a Random Question")
    mock_question_output = gr.Textbox(label="🎤 AI-Generated Interview Question")
    mock_button.click(ask_interview_question, outputs=mock_question_output)


# Run the App
if __name__ == "__main__":
    iface.launch()
