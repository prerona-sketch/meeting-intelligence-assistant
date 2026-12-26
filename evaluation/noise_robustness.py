import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import librosa
from pathlib import Path
from jiwer import process_words
from models.wav2vec_asr import Wav2Vec2ASR

DATASET_PATH = Path("./data/raw/LibriSpeech/dev-clean")
MODEL_PATH = "facebook/wav2vec2-base-960h"

SNR_LEVELS = [20, 10, 5]
NUM_FILES = 20

def add_noise(audio, snr_db):
    signal_power = np.mean(audio ** 2)

    if signal_power == 0:
        return audio

    noise = np.random.normal(0, 1, len(audio))
    noise_power = np.mean(noise ** 2)

    required_noise_power = signal_power / (10 ** (snr_db / 10))
    noise = noise * np.sqrt(required_noise_power / noise_power)

    noisy_audio = audio + noise

    return noisy_audio


def get_reference(audio_path):
    transcript_file = audio_path.parent / (
        f"{audio_path.parent.parent.name}-{audio_path.parent.name}.trans.txt"
    )

    with open(transcript_file, "r", encoding="utf-8") as file:
        for line in file:
            parts = line.strip().split(" ", 1)

            if parts[0] == audio_path.stem:
                return parts[1]

    return None


np.random.seed(42)

asr = Wav2Vec2ASR(MODEL_PATH)

audio_files = sorted(DATASET_PATH.rglob("*.flac"))[:NUM_FILES]

results = {"Clean": [], 20: [], 10: [], 5: []}

for index, audio_path in enumerate(audio_files, start=1):

    print(f"\nProcessing {index}/{len(audio_files)}: {audio_path.name}")

    reference = get_reference(audio_path)

    if reference is None:
        print("Reference not found. Skipping.")
        continue

    audio, sr = librosa.load(audio_path, sr=16000, mono=True)

    # Clean audio
    clean_prediction = asr.transcribe(str(audio_path))
    results["Clean"].append((reference, clean_prediction))

    # Noisy audio
    for snr in SNR_LEVELS:

        noisy_audio = add_noise(audio, snr)

        inputs = asr.processor(
            noisy_audio,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True
        )

        import torch

        with torch.no_grad():
            logits = asr.model(inputs.input_values).logits

        predicted_ids = torch.argmax(logits, dim=-1)

        prediction = asr.processor.batch_decode(predicted_ids)[0]

        results[snr].append((reference, prediction))


print("\n========== NOISE ROBUSTNESS RESULTS ==========")

for condition, pairs in results.items():

    references = [pair[0] for pair in pairs]
    predictions = [pair[1] for pair in pairs]

    if references:
        result = process_words(references, predictions)
        print(f"{condition}: WER = {result.wer * 100:.2f}%")
