from pathlib import Path
import librosa
import torch
import json
import argparse
import csv

from models.vad import VoiceActivityDetector
from models.wav2vec_asr import Wav2Vec2ASR
from models.diarization import SpeakerDiarizer


MODEL_PATH = "./wav2vec2-base-960h"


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


def align_vad_with_speakers(speech_segments, speaker_segments, min_length=0.2):
    """Split VAD speech segments at speaker-turn boundaries so mixed turns keep their labels.

    Single-speaker VAD segments are kept intact to avoid clipping word edges.
    When multiple speakers overlap a VAD segment, it is split at turn boundaries;
    simultaneous overlap slices of at least ``min_length`` seconds are labelled
    with all active speakers joined by ``" + "`` instead of attributing everything
    to one speaker.
    """
    aligned = []
    for seg in speech_segments:
        v_start = float(seg["start"])
        v_end = float(seg["end"])
        if v_end <= v_start:
            continue

        overlapping = []
        for turn in speaker_segments:
            t_start = max(v_start, float(turn["start"]))
            t_end = min(v_end, float(turn["end"]))
            if t_end > t_start:
                overlapping.append((t_start, t_end, str(turn["speaker"])))

        if not overlapping:
            aligned.append({"start": v_start, "end": v_end, "speaker": "UNKNOWN"})
            continue

        speakers = {speaker for _, _, speaker in overlapping}
        if len(speakers) == 1:
            speaker = next(iter(speakers))
            aligned.append({"start": v_start, "end": v_end, "speaker": speaker})
            continue

        # Multiple speakers occur inside this VAD segment: split on turn boundaries.
        boundaries = sorted({v_start, v_end} | {t for s, e, _ in overlapping for t in (s, e)})
        pieces = []
        for b_start, b_end in zip(boundaries, boundaries[1:]):
            if b_end - b_start < min_length - 1e-6:
                continue
            active = sorted({
                speaker
                for s, e, speaker in overlapping
                if s < b_end and e > b_start
            })
            if not active:
                label = "UNKNOWN"
            elif len(active) == 1:
                label = active[0]
            else:
                label = " + ".join(active)

            if pieces and pieces[-1]["speaker"] == label and abs(b_start - pieces[-1]["end"]) <= 1e-6:
                pieces[-1]["end"] = round(b_end, 3)
            else:
                pieces.append({
                    "start": round(b_start, 3),
                    "end": round(b_end, 3),
                    "speaker": label,
                })

        if pieces:
            aligned.extend(pieces)
        else:
            aligned.append({
                "start": v_start,
                "end": v_end,
                "speaker": " + ".join(sorted(speakers)),
            })

    return aligned


class MeetingPipeline:

    def __init__(self):

        print("Initializing meeting pipeline...\n")

        self.vad = VoiceActivityDetector()
        self.asr = Wav2Vec2ASR(MODEL_PATH)
        self.diarizer = SpeakerDiarizer()

        print("\nMeeting pipeline initialized!")

    def transcribe_wav2vec(self, speech_audio):
        inputs = self.asr.processor(
            speech_audio, sampling_rate=16000,
            return_tensors="pt", padding=True
        )
        with torch.no_grad():
            logits = self.asr.model(inputs.input_values.to(self.asr.device)).logits
        ids = torch.argmax(logits, dim=-1)
        text = self.asr.processor.batch_decode(ids)[0].strip().lower()
        if text:
            text = text[0].upper() + text[1:]
            if text[-1] not in ".!?":
                text += "."
        return text

    def process(self, audio_path, segmentation="vad", transcribe=None):

        if segmentation not in ("vad", "turns"):
            raise ValueError(f"Unsupported segmentation mode: {segmentation}")

        transcribe = transcribe or self.transcribe_wav2vec

        # Load audio once
        audio, sample_rate = librosa.load(
            audio_path,
            sr=16000,
            mono=True
        )

        # Step 1: Identify speakers
        print("\nIdentifying speakers...")
        speaker_segments = self.diarizer.diarize(audio)

        # Step 2: Build speaker-aligned speech segments
        if segmentation == "vad":
            print("\nDetecting speech...")
            speech_segments = self.vad.detect_speech(audio)
            segments = align_vad_with_speakers(speech_segments, speaker_segments)
        else:
            segments = turns_to_segments(speaker_segments)

        # Step 3: Transcribe each segment
        print("\nTranscribing speech...\n")

        results = []

        for segment in segments:

            start = int(segment["start"] * sample_rate)
            end = int(segment["end"] * sample_rate)

            speech_audio = audio[start:end]

            if len(speech_audio) == 0:
                continue

            transcription = transcribe(speech_audio)

            results.append({
                "start": segment["start"],
                "end": segment["end"],
                "speaker": segment["speaker"],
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
        help="Transcribe speaker-split VAD segments (default) or diarization speaker turns"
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