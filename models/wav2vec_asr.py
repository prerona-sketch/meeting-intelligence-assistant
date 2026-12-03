
import torch
import librosa
import numpy as np
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor


class Wav2Vec2ASR:

    def __init__(self, model_path):
        self.device = torch.device("cpu")

        print("Loading Wav2Vec2 model...")

        self.processor = Wav2Vec2Processor.from_pretrained(model_path)

        self.model = Wav2Vec2ForCTC.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()

        print("Model loaded successfully!")

    def transcribe(self, audio_path):

        # Load audio and resample to 16 kHz
        audio, sample_rate = librosa.load(
            audio_path,
            sr=16000,
            mono=True
        )

        # Convert audio into model input
        inputs = self.processor(
            audio,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True
        )

        input_values = inputs.input_values.to(self.device)

        # Perform speech recognition
        with torch.no_grad():
            logits = self.model(input_values).logits

        # CTC decoding
        predicted_ids = torch.argmax(logits, dim=-1)

        transcription = self.processor.batch_decode(
            predicted_ids
        )[0]

        return transcription