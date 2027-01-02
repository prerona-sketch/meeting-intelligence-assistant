"""Compare Wav2Vec2 and Whisper on the same clean and noisy LibriSpeech clips.

Run from the project folder: python evaluation/compare_models.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import librosa
import numpy as np
import torch
from jiwer import wer
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

from models.wav2vec_asr import Wav2Vec2ASR

DATASET = Path("data/raw/LibriSpeech/dev-clean")
CLIPS_PER_SPEAKER = int(sys.argv[1]) if len(sys.argv) > 1 else 3
CONDITIONS = [None, 20, 10, 5]  # None means clean, numbers are SNR in dB


def reference_text(path):
    transcript = path.parent / f"{path.parent.parent.name}-{path.parent.name}.trans.txt"
    for line in transcript.read_text(encoding="utf-8").splitlines():
        name, text = line.split(" ", 1)
        if name == path.stem:
            return text
    raise ValueError(f"No reference for {path.name}")


def add_noise(audio, snr_db, rng):
    noise = rng.standard_normal(len(audio))
    target_power = np.mean(audio ** 2) / (10 ** (snr_db / 10))
    noise *= np.sqrt(target_power / np.mean(noise ** 2))
    return (audio + noise).astype(np.float32)


wav2vec = Wav2Vec2ASR("./wav2vec2-base-960h")
processor = WhisperProcessor.from_pretrained("./whisper-base")
whisper = WhisperForConditionalGeneration.from_pretrained("./whisper-base").eval()
spellings = json.loads(Path("whisper-base/normalizer.json").read_text(encoding="utf-8"))
normalize = EnglishTextNormalizer(spellings)

clips = []
for speaker in sorted(p for p in DATASET.iterdir() if p.is_dir()):
    files = sorted(speaker.rglob("*.flac"))
    # Whisper handles at most 30 seconds per input, so skip longer clips
    files = [f for f in files if librosa.get_duration(path=f) <= 30]
    clips.extend(files[:CLIPS_PER_SPEAKER])

print(f"Comparing on {len(clips)} clips")
rng = np.random.default_rng(42)
references = []
outputs = {(model, c): [] for model in ("Wav2Vec2", "Whisper") for c in CONDITIONS}

for index, path in enumerate(clips, start=1):
    print(f"{index}/{len(clips)}: {path.name}", flush=True)
    audio, _ = librosa.load(path, sr=16000, mono=True)
    references.append(normalize(reference_text(path)))

    for snr in CONDITIONS:
        # Both models get exactly the same audio
        sample = audio if snr is None else add_noise(audio, snr, rng)

        with torch.no_grad():
            inputs = wav2vec.processor(sample, sampling_rate=16000, return_tensors="pt")
            ids = torch.argmax(wav2vec.model(inputs.input_values).logits, dim=-1)
            text = wav2vec.processor.batch_decode(ids)[0]
            outputs["Wav2Vec2", snr].append(normalize(text))

            features = processor(sample, sampling_rate=16000, return_tensors="pt")
            ids = whisper.generate(features.input_features, language="en", task="transcribe")
            text = processor.batch_decode(ids, skip_special_tokens=True)[0]
            outputs["Whisper", snr].append(normalize(text))

print(f"\n========== RESULTS ({len(clips)} clips) ==========")
print(f"{'Condition':<12}{'Wav2Vec2':>10}{'Whisper':>10}")
for snr in CONDITIONS:
    name = "Clean" if snr is None else f"{snr} dB"
    scores = [wer(references, outputs[m, snr]) * 100 for m in ("Wav2Vec2", "Whisper")]
    print(f"{name:<12}{scores[0]:>9.2f}%{scores[1]:>9.2f}%")
