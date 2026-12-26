from pathlib import Path
import librosa
import torch
import json
import argparse
import csv

from models.vad import VoiceActivityDetector
from models.wav2vec_asr import Wav2Vec2ASR
from models.diarization import SpeakerDiarizer


MODEL_PATH = "facebook/wav2vec2-base-960h"


def turns_to_segments(turns, max_gap=0.5, max_length=30.0, min_length=0.2):
    """Merge neighbouring turns by one speaker and split very long ones."""
    merged = []
    for turn in sorted(turns, key=lambda t: t["start"]):
        last = merged[-1] if merged else None
        if (last and last["speaker"] == turn["speaker"]
                and turn["start"] - last["end"] <= max_gap):
            last["end"] = max(last["end"], turn["end"])
        else:
            merged.append(dict(turn))

    segments = []
    for turn in merged:
        start = turn["start"]
        while turn["end"] - start >= min_length:
            end = min(start + max_length, turn["end"])
            segments.append({**turn, "start": start, "end": end})
            start = end
    return segments


class MeetingPipeline:

    def __init__(self):

        print("Initializing meeting pipeline...\n")

        self.vad = VoiceActivityDetector()
        self.asr = Wav2Vec2ASR(MODEL_PATH)
        self.diarizer = SpeakerDiarizer()

        print("\nMeeting pipeline initialized!")

    def process(self, audio_path, segmentation="vad"):

        # Load audio once
        audio, sample_rate = librosa.load(
            audio_path,
            sr=16000,
            mono=True
        )

        # Step 1: Detect speech
        print("\nDetecting speech...")
        speech_segments = self.vad.detect_speech(audio)

        # Step 2: Identify speakers
        print("\nIdentifying speakers...")
        speaker_segments = self.diarizer.diarize(audio)

        # Step 3: Transcribe speech segments
        print("\nTranscribing speech...\n")

        results = []

        if segmentation == "turns":
            speech_segments = turns_to_segments(speaker_segments)

        for segment in speech_segments:

            start = int(segment["start"] * sample_rate)
            end = int(segment["end"] * sample_rate)

            speech_audio = audio[start:end]

            if len(speech_audio) == 0:
                continue

            inputs = self.asr.processor(
                speech_audio,
                sampling_rate=16000,
                return_tensors="pt",
                padding=True
            )

            input_values = inputs.input_values.to(self.asr.device)

            with torch.no_grad():
                logits = self.asr.model(input_values).logits

            predicted_ids = torch.argmax(logits, dim=-1)

            transcription = self.asr.processor.batch_decode(
                predicted_ids
            )[0]
            transcription = transcription.strip().lower()

            if transcription:
                transcription = transcription[0].upper() + transcription[1:]

                if transcription[-1] not in ".!?":
                    transcription += "."

            # Step 4: Assign speaker using maximum time overlap
            best_speaker = "UNKNOWN"
            max_overlap = 0.0

            for speaker_segment in speaker_segments:

                overlap = max(
                    0,
                    min(segment["end"], speaker_segment["end"])
                    - max(segment["start"], speaker_segment["start"])
                )

                if overlap > max_overlap:
                    max_overlap = overlap
                    best_speaker = speaker_segment["speaker"]

            results.append({
                "start": segment["start"],
                "end": segment["end"],
                "speaker": best_speaker,
                "text": transcription
            })

        return results


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Meeting Intelligence Assistant"
    )

    parser.add_argument(
        "audio",
        type=str,
        help="Path to the input audio file (.wav, .mp3, .flac)"
    )

    parser.add_argument(
        "--segmentation",
        choices=["vad", "turns"],
        default="vad",
        help="Transcribe VAD segments (default) or diarization speaker turns"
    )

    args = parser.parse_args()

    audio_path = Path(args.audio)

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    if audio_path.suffix.lower() not in [".wav", ".mp3", ".flac"]:
        raise ValueError("Supported formats: WAV, MP3, FLAC")

    print("Processing:", audio_path)

    pipeline = MeetingPipeline()

    results = pipeline.process(str(audio_path), args.segmentation)

    print("\n" + "=" * 55)
    print("MEETING TRANSCRIPT")
    print("=" * 55)

    for segment in results:

        print(
            f"[{segment['start']:.2f}s - {segment['end']:.2f}s] "
            f"{segment['speaker']}: {segment['text']}"
        )

    print("\nTotal transcript segments:", len(results))

    output_path = Path("data/processed") / f"{audio_path.stem}_{args.segmentation}_transcript.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print(f"\nTranscript saved to: {output_path}")
    csv_path = Path("data/processed") / f"{audio_path.stem}_{args.segmentation}_transcript.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["start", "end", "speaker", "text"]
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"CSV transcript saved to: {csv_path}")