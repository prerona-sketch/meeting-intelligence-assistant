
from pathlib import Path
import librosa
import torch
import numpy as np
import time

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate

from models.diarization import SpeakerDiarizer


audio_path = "data/raw/ES2002a.Mix-Headset.wav"
rttm_path = "data/raw/ES2002a.rttm"

# Load reference annotations from RTTM
reference = Annotation()

with open(rttm_path, "r", encoding="utf-8") as file:
    for line in file:
        fields = line.strip().split()

        if len(fields) < 8:
            continue

        start = float(fields[3])
        duration = float(fields[4])
        end = start + duration
        speaker = fields[7]

        reference[Segment(start, end)] = speaker

print("Reference speakers:", reference.labels())
print("Reference segments:", len(reference))

# Evaluate only regions covered by reference word annotations.
# The RTTM contains word-level annotations, not complete speech-turn regions.
uem = reference.get_timeline().support()

# Load audio
audio, sample_rate = librosa.load(
    audio_path,
    sr=16000,
    mono=True
)

waveform = torch.from_numpy(
    np.asarray(audio, dtype=np.float32)
).unsqueeze(0)

audio_input = {
    "waveform": waveform,
    "sample_rate": sample_rate
}

# Run diarization
diarizer = SpeakerDiarizer()

start_time = time.time()
output = diarizer.pipeline(audio_input)
inference_time = time.time() - start_time

# Create hypothesis using original timestamps
hypothesis = Annotation()

for turn, speaker in output.speaker_diarization:
    hypothesis[turn] = str(speaker)

print("\nPredicted speakers:", hypothesis.labels())
print("Predicted segments:", len(hypothesis))
print(f"Inference time: {inference_time:.2f} seconds")

# Calculate DER
der_metric = DiarizationErrorRate()

der = der_metric(
    reference,
    hypothesis,
    uem=uem
)

print("\nAMI Diarization Evaluation")
print("--------------------------")
print(f"DER: {der:.4f}")
print(f"DER (%): {der * 100:.2f}%")
