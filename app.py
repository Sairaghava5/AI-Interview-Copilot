import whisper

# Load the Whisper AI model
model = whisper.load_model("base")

def transcribe_audio(audio_file):
    """Converts spoken question into text using Whisper AI"""
    result = model.transcribe(audio_file)
from transformers import pipeline

# Load an AI model for text generation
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

    
    return result["text"]
