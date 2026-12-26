
import torch
import librosa
import numpy as np

from silero_vad import load_silero_vad, get_speech_timestamps


class VoiceActivityDetector:

    def __init__(self):
        print("Loading Silero VAD model...")

        self.model = load_silero_vad()

        print("Silero VAD loaded successfully!")

    def detect_speech(self, audio_path):

        # Accept a file path or audio already loaded at 16 kHz
        if isinstance(audio_path, np.ndarray):
            audio, sr = audio_path, 16000
        else:
            audio, sr = librosa.load(audio_path, sr=16000, mono=True)

        # Convert NumPy array to PyTorch tensor
        audio_tensor = torch.from_numpy(
            np.asarray(audio, dtype=np.float32)
        )

        # Detect speech regions
        speech_timestamps = get_speech_timestamps(
            audio_tensor,
            self.model,
            threshold=0.5,
            sampling_rate=16000,
            min_speech_duration_ms=250,
            min_silence_duration_ms=100,
            return_seconds=True
        )

        return speech_timestamps
