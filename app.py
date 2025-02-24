import whisper

# Load the Whisper AI model
model = whisper.load_model("base")

def transcribe_audio(audio_file):
    """Converts spoken question into text using Whisper AI"""
    result = model.transcribe(audio_file)
    return result["text"]
