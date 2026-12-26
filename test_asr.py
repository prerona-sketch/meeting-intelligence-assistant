
from models.wav2vec_asr import Wav2Vec2ASR
from pathlib import Path

MODEL_PATH = "facebook/wav2vec2-base-960h"

# Find the first audio file
audio_files = list(
    Path("./data/raw/LibriSpeech/dev-clean").rglob("*.flac")
)

if not audio_files:
    raise FileNotFoundError("No FLAC audio files found!")

audio_path = audio_files[0]

print("Audio file:", audio_path)

# Load model
asr = Wav2Vec2ASR(MODEL_PATH)

# Generate transcript
transcription = asr.transcribe(str(audio_path))

print("\nRecognized Speech:")
print(transcription)
