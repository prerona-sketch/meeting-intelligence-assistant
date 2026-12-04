from pathlib import Path
import librosa
import time

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate

speaker_files = [
    Path("data/raw/LibriSpeech/dev-clean/1272/128104/1272-128104-0000.flac"),
    Path("data/raw/LibriSpeech/dev-clean/1462/170138/1462-170138-0000.flac"),
    Path("data/raw/LibriSpeech/dev-clean/1673/143396/1673-143396-0000.flac"),
]

sample_rate = 16000
silence_duration = 1.0

current_time = 0.0

reference_segments = []

for index, path in enumerate(speaker_files):

    audio, _ = librosa.load(
        str(path),
        sr=sample_rate,
        mono=True
    )

    duration = len(audio) / sample_rate

    reference_segments.append({
        "start": current_time,
        "end": current_time + duration,
        "speaker": f"SPEAKER_{index:02d}"
    })

    current_time += duration + silence_duration

print("Reference speaker annotations:\n")

for segment in reference_segments:
    print(segment)

# Create reference annotation
reference = Annotation()

for segment in reference_segments:
    reference[Segment(segment["start"], segment["end"])] = segment["speaker"]

# Run diarization model
from models.diarization import SpeakerDiarizer

audio_path = "data/processed/multispeaker_test.wav"

diarizer = SpeakerDiarizer()

start_time = time.time()
predicted_segments = diarizer.diarize(audio_path)
end_time = time.time()

inference_time = end_time - start_time

print(f"\nDiarization inference time: {inference_time:.2f} seconds")

# Create hypothesis annotation
hypothesis = Annotation()

for segment in predicted_segments:
    hypothesis[Segment(segment["start"], segment["end"])] = segment["speaker"]

print("\nReference annotation:")
print(reference)

print("\nPredicted annotation:")
print(hypothesis)

# Calculate Diarization Error Rate
der_metric = DiarizationErrorRate()

der = der_metric(reference, hypothesis)

print("\nDiarization Evaluation:")
print(f"DER: {der:.4f}")
print(f"DER (%): {der * 100:.2f}%")