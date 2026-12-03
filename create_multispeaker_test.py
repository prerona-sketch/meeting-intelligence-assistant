
from pathlib import Path
import librosa
import numpy as np
import soundfile as sf

speaker_files = [
    Path("data/raw/LibriSpeech/dev-clean/1272/128104/1272-128104-0000.flac"),
    Path("data/raw/LibriSpeech/dev-clean/1462/170138/1462-170138-0000.flac"),
    Path("data/raw/LibriSpeech/dev-clean/1673/143396/1673-143396-0000.flac"),
]

sample_rate = 16000
silence_duration = 1.0

audio_parts = []

for path in speaker_files:
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    audio, _ = librosa.load(
        str(path),
        sr=sample_rate,
        mono=True
    )

    audio_parts.append(audio)

    # Add one second of silence between speakers
    audio_parts.append(
        np.zeros(int(sample_rate * silence_duration), dtype=np.float32)
    )

combined_audio = np.concatenate(audio_parts)

output_path = Path("data/processed/multispeaker_test.wav")
output_path.parent.mkdir(parents=True, exist_ok=True)

sf.write(str(output_path), combined_audio, sample_rate)

print("Multi-speaker test recording created!")
print("Output:", output_path)
print("Duration:", round(len(combined_audio) / sample_rate, 2), "seconds")
print("Number of source speakers:", len(speaker_files))
