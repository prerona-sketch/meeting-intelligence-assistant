
from pathlib import Path
import librosa
import torch

from models.vad import VoiceActivityDetector
from models.wav2vec_asr import Wav2Vec2ASR


# Paths
MODEL_PATH = "facebook/wav2vec2-base-960h"
DATASET_PATH = Path("./data/raw/LibriSpeech/dev-clean")

# Find an audio file
audio_files = sorted(DATASET_PATH.rglob("*.flac"))

if not audio_files:
    raise FileNotFoundError("No FLAC audio files found!")

audio_path = audio_files[0]

print("Audio file:", audio_path)


# Step 1: Load audio
audio, sr = librosa.load(
    str(audio_path),
    sr=16000,
    mono=True
)


# Step 2: Detect speech using VAD
vad = VoiceActivityDetector()

segments = vad.detect_speech(str(audio_path))

print("\nDetected speech segments:", len(segments))


# Step 3: Load Wav2Vec2
asr = Wav2Vec2ASR(MODEL_PATH)


# Step 4: Transcribe each speech segment
print("\nTranscribing speech segments...\n")

for index, segment in enumerate(segments, start=1):

    start = int(segment["start"] * sr)
    end = int(segment["end"] * sr)

    speech_audio = audio[start:end]

    if len(speech_audio) == 0:
        continue

    inputs = asr.processor(
        speech_audio,
        sampling_rate=16000,
        return_tensors="pt",
        padding=True
    )

    with torch.no_grad():
        logits = asr.model(inputs.input_values).logits

    predicted_ids = torch.argmax(logits, dim=-1)

    transcription = asr.processor.batch_decode(
        predicted_ids
    )[0]

    print(f"Segment {index}:")
    print(f"Time: {segment['start']:.2f}s - {segment['end']:.2f}s")
    print("Transcript:", transcription)
    print()
