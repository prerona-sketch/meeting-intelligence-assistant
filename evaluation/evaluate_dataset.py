import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from pathlib import Path
from jiwer import process_words
from models.wav2vec_asr import Wav2Vec2ASR

DATASET_PATH = Path("./data/raw/LibriSpeech/dev-clean")
MODEL_PATH = "facebook/wav2vec2-base-960h"
NUM_FILES = int(sys.argv[1]) if len(sys.argv) > 1 else 500

# Load the ASR model once
asr = Wav2Vec2ASR(MODEL_PATH)

total_reference = []
total_predictions = []

audio_files = sorted(DATASET_PATH.rglob("*.flac"))[:NUM_FILES]

if not audio_files:
    raise FileNotFoundError("No audio files found!")

for index, audio_path in enumerate(audio_files, start=1):

    # Corresponding transcript file
    transcript_file = audio_path.parent / (
        f"{audio_path.parent.parent.name}-{audio_path.parent.name}.trans.txt"
    )

    with open(transcript_file, "r", encoding="utf-8") as file:
        lines = file.readlines()

    reference = None

    for line in lines:
        parts = line.strip().split(" ", 1)

        if parts[0] == audio_path.stem:
            reference = parts[1]
            break

    if reference is None:
        print("Reference missing:", audio_path.name)
        continue

    prediction = asr.transcribe(str(audio_path))

    total_reference.append(reference)
    total_predictions.append(prediction)

    result = process_words(reference, prediction)

    print(f"\nRecording {index}: {audio_path.name}")
    print(f"WER: {result.wer * 100:.2f}%")

# Overall evaluation
overall = process_words(
    total_reference,
    total_predictions
)

print("\n========== FINAL RESULTS ==========")
print("Total recordings:", len(total_reference))
print(f"Overall WER: {overall.wer * 100:.2f}%")
print("Substitutions:", overall.substitutions)
print("Deletions:", overall.deletions)
print("Insertions:", overall.insertions)
