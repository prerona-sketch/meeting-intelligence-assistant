from pathlib import Path
from models.vad import VoiceActivityDetector

DATASET_PATH = Path("./data/raw/LibriSpeech/dev-clean")

audio_files = sorted(DATASET_PATH.rglob("*.flac"))

if not audio_files:
    raise FileNotFoundError("No audio files found!")

audio_path = audio_files[0]

print("Audio file:", audio_path)

vad = VoiceActivityDetector()

segments = vad.detect_speech(str(audio_path))

print("\nDetected speech segments:")

for index, segment in enumerate(segments, start=1):
    print(
        f"Segment {index}: "
        f"Start = {segment['start']:.2f}s, "
        f"End = {segment['end']:.2f}s"
    )

print("\nTotal speech segments:", len(segments))