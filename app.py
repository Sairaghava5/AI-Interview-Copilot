import whisper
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
generator = pipeline("text-generation", model="mistralai/Mistral-7B")

def generate_answer(question):
    """
    Generates a structured, professional answer to an interview question.

    Parameters:
        question (str): The interview question in text format.

    Returns:
        str: AI-generated professional answer.
    """
    prompt = f"Provide a strong professional answer to this interview question: {question}"
    
    # Generate response using AI model
    response = generator(prompt, max_length=100, num_return_sequences=1)
    
    return response[0]['generated_text']

# Main Function: Converts Speech to Text and Generates AI Answer
def interview_ai(audio_file):
    """AI-powered Interview Copilot: Converts speech to text & generates answers"""
    
    # Step 1: Convert spoken question to text
    question = transcribe_audio(audio_file)
    
    # Step 2: Generate an AI-based interview answer
    answer = generate_answer(question)
    
    return question, answer  # Display both question & answer

# Create Gradio Web UI
iface = gr.Interface(
    fn=interview_ai,
    inputs=gr.Audio(source="microphone", type="filepath"),  # Takes live microphone input
    outputs=["text", "text"],  # Shows both the transcribed question & AI response
    title="🎤 AI Interview Copilot",
    description="Speak into your microphone and get instant AI-generated answers for interview questions."
)

# Run the App
if __name__ == "__main__":
    iface.launch()
