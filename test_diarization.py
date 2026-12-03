
from models.diarization import SpeakerDiarizer

audio_path = "data/processed/multispeaker_test.wav"

print("Testing diarization on:", audio_path)

diarizer = SpeakerDiarizer()

segments = diarizer.diarize(audio_path)

print("\nSpeaker diarization results:\n")

for segment in segments:
    print(
        f"{segment['speaker']} speaks from "
        f"{segment['start']:.2f}s to "
        f"{segment['end']:.2f}s"
    )

detected_speakers = set(
    segment["speaker"] for segment in segments
)

print("\nTotal segments:", len(segments))
print("Detected speakers:", len(detected_speakers))
print("Speaker labels:", sorted(detected_speakers))
