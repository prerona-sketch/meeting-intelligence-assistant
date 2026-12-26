
import torch
import librosa
import numpy as np

from pyannote.audio import Pipeline


class SpeakerDiarizer:

    def __init__(self):
        print("Loading speaker diarization model...")

        self.pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-community-1"
        )

        print("Speaker diarization model loaded successfully!")

    def diarize(self, audio_path):

        # Accept a file path or audio already loaded at 16 kHz
        if isinstance(audio_path, np.ndarray):
            audio, sample_rate = audio_path, 16000
        else:
            audio, sample_rate = librosa.load(audio_path, sr=16000, mono=True)

        # Convert audio into a PyTorch waveform
        waveform = torch.from_numpy(
            np.asarray(audio, dtype=np.float32)
        ).unsqueeze(0)

        # Pass waveform directly to pyannote
        audio_input = {
            "waveform": waveform,
            "sample_rate": sample_rate
        }

        output = self.pipeline(audio_input)

        # Store speaker information
        speaker_segments = []

        for turn, speaker in output.speaker_diarization:

            segment = {
                "start": round(turn.start, 2),
                "end": round(turn.end, 2),
                "speaker": str(speaker)
            }

            speaker_segments.append(segment)

        return speaker_segments