
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.vad import VoiceActivityDetector


DATASET_PATH = Path("./data/raw/LibriSpeech/dev-clean")

# Find 20 audio recordings
audio_files = sorted(DATASET_PATH.rglob("*.flac"))[:20]

if not audio_files:
    raise FileNotFoundError("No FLAC audio files found!")

# Load VAD model
vad = VoiceActivityDetector()

total_segments = 0
total_recordings = 0

print("\nVAD Evaluation\n")

for index, audio_path in enumerate(audio_files, start=1):

    segments = vad.detect_speech(str(audio_path))

    total_segments += len(segments)
    total_recordings += 1

    print(f"Recording {index}: {audio_path.name}")
    print(f"Detected speech segments: {len(segments)}")

    for segment in segments:
        duration = segment["end"] - segment["start"]

        print(
            f"  Start: {segment['start']:.2f}s | "
            f"End: {segment['end']:.2f}s | "
            f"Duration: {duration:.2f}s"
        )

    print()

print("=" * 45)
print("VAD Evaluation Summary")
print("=" * 45)

print("Total recordings:", total_recordings)
print("Total speech segments:", total_segments)

if total_recordings > 0:
    print(
        "Average segments per recording:",
        round(total_segments / total_recordings, 2)
    )
