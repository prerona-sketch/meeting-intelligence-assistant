"""Compare Wav2Vec2 and Whisper-base WER on AMI meetings using shared Silero VAD segments.

Usage:
    python evaluation/compare_ami_wer.py ES2004a IS1009a TS3003a EN2002a \
        --audio-dir data/raw \
        --words-dir data/raw/ami_words \
        --rttm-dir data/raw/ami_setup/only_words/rttms/test

Both models transcribe the exact same packed Silero VAD chunks (consecutive VAD
segments merged up to <= 30s for Whisper), and references and hypotheses are
normalized with Whisper's EnglishTextNormalizer.
Note: Words are ordered by start time from manual XML annotations, so overlapping
speech in Mix-Headset audio raises WER for both models.
"""
import argparse
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import librosa
import torch
from jiwer import process_words
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

from models.vad import VoiceActivityDetector
from models.wav2vec_asr import Wav2Vec2ASR


def load_reference(words_dir: Path, meeting: str) -> str:
    words = []
    for path in sorted(words_dir.glob(f"{meeting}.*.words.xml")):
        for node in ET.parse(path).getroot():
            if (
                node.tag == "w"
                and node.text
                and node.get("starttime")
                and not node.get("punc")
            ):
                words.append((float(node.get("starttime")), node.text))
    if not words:
        raise FileNotFoundError(f"No words found for {meeting} in {words_dir}")
    return " ".join(word for _, word in sorted(words))


def compute_overlap_pct(rttm_path: Path):
    """Return % of speech time where 2+ speakers overlap, from an RTTM file."""
    if not rttm_path.exists():
        return None
    events = []
    for line in rttm_path.read_text(encoding="utf-8").splitlines():
        fields = line.strip().split()
        if len(fields) < 8 or fields[0] != "SPEAKER":
            continue
        start = float(fields[3])
        end = start + float(fields[4])
        if end > start:
            events.append((start, 1))
            events.append((end, -1))
    if not events:
        return None
    events.sort(key=lambda item: (item[0], item[1]))
    active = 0
    prev_t = events[0][0]
    speech_dur = 0.0
    overlap_dur = 0.0
    for t, delta in events:
        dt = t - prev_t
        if dt > 0:
            if active >= 1:
                speech_dur += dt
            if active >= 2:
                overlap_dur += dt
        active += delta
        prev_t = t
    if speech_dur == 0:
        return 0.0
    return (overlap_dur / speech_dur) * 100.0


def pack_vad_segments(segments, max_length: float = 30.0):
    """Merge consecutive VAD segments whose combined span stays <= max_length seconds.

    Reduces Whisper's fixed 30s-encoder overhead by ~5-7x and gives both models
    fuller sentence context instead of sub-second fragments.
    """
    chunks = []
    for seg in segments:
        start = float(seg["start"])
        end = float(seg["end"])
        while end - start > max_length:
            chunks.append({"start": start, "end": start + max_length})
            start += max_length
        if end <= start:
            continue
        if chunks and end - chunks[-1]["start"] <= max_length:
            chunks[-1]["end"] = end
        else:
            chunks.append({"start": start, "end": end})
    return chunks


def transcribe_wav2vec(asr: Wav2Vec2ASR, chunks, audio, sr: int):
    texts = []
    t0 = time.perf_counter()
    for i, seg in enumerate(chunks, start=1):
        clip = audio[int(seg["start"] * sr):int(seg["end"] * sr)]
        if len(clip) == 0:
            continue
        inputs = asr.processor(clip, sampling_rate=sr, return_tensors="pt", padding=True)
        with torch.no_grad():
            logits = asr.model(inputs.input_values.to(asr.device)).logits
        ids = torch.argmax(logits, dim=-1)
        text = asr.processor.batch_decode(ids)[0].strip()
        if text:
            texts.append(text)
        if i % 10 == 0 or i == len(chunks):
            print(f"    Wav2Vec2 {i}/{len(chunks)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return " ".join(texts), time.perf_counter() - t0


def transcribe_whisper(processor, model, chunks, audio, sr: int):
    texts = []
    t0 = time.perf_counter()
    for i, seg in enumerate(chunks, start=1):
        clip = audio[int(seg["start"] * sr):int(seg["end"] * sr)]
        if len(clip) == 0:
            continue
        features = processor(clip, sampling_rate=sr, return_tensors="pt").input_features
        with torch.no_grad():
            ids = model.generate(features, language="en", task="transcribe")
        text = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        if text:
            texts.append(text)
        if i % 10 == 0 or i == len(chunks):
            print(f"    Whisper  {i}/{len(chunks)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return " ".join(texts), time.perf_counter() - t0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("meetings", nargs="+", help="e.g. ES2004a IS1009a TS3003a EN2002a")
    parser.add_argument("--audio-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--words-dir", type=Path, default=Path("data/raw/ami_words"))
    parser.add_argument("--rttm-dir", type=Path, default=None)
    parser.add_argument("--max-seg-sec", type=float, default=30.0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/ami_wer_comparison.json"),
    )
    args = parser.parse_args()

    vad = VoiceActivityDetector()
    wav2vec = Wav2Vec2ASR("./wav2vec2-base-960h")
    processor = WhisperProcessor.from_pretrained("./whisper-base")
    whisper = WhisperForConditionalGeneration.from_pretrained("./whisper-base").eval()
    spellings = json.loads(Path("whisper-base/normalizer.json").read_text(encoding="utf-8"))
    normalize = EnglishTextNormalizer(spellings)

    all_refs = []
    all_w2v = []
    all_whisp = []
    rows = []

    for meeting in args.meetings:
        audio_path = args.audio_dir / f"{meeting}.Mix-Headset.wav"
        print(f"\n=== {meeting} ===", flush=True)
        audio, sr = librosa.load(str(audio_path), sr=16000, mono=True)
        duration_sec = len(audio) / sr

        raw_segments = vad.detect_speech(audio)
        chunks = pack_vad_segments(raw_segments, args.max_seg_sec)
        overlap_pct = (
            compute_overlap_pct(args.rttm_dir / f"{meeting}.rttm")
            if args.rttm_dir
            else None
        )
        print(
            f"Duration: {duration_sec / 60:.1f} min | Raw VAD: {len(raw_segments)} -> Packed (<= {args.max_seg_sec:.0f}s): {len(chunks)}"
            + (f" | Overlap: {overlap_pct:.1f}%" if overlap_pct is not None else ""),
            flush=True,
        )

        ref_norm = normalize(load_reference(args.words_dir, meeting))

        w2v_raw, w2v_sec = transcribe_wav2vec(wav2vec, chunks, audio, sr)
        w2v_norm = normalize(w2v_raw)
        w2v_res = process_words(ref_norm, w2v_norm)

        whisp_raw, whisp_sec = transcribe_whisper(processor, whisper, chunks, audio, sr)
        whisp_norm = normalize(whisp_raw)
        whisp_res = process_words(ref_norm, whisp_norm)

        all_refs.append(ref_norm)
        all_w2v.append(w2v_norm)
        all_whisp.append(whisp_norm)

        ref_words = w2v_res.hits + w2v_res.substitutions + w2v_res.deletions
        row = {
            "meeting": meeting,
            "duration_min": round(duration_sec / 60, 2),
            "vad_chunks": len(chunks),
            "ref_words": ref_words,
            "overlap_pct": round(overlap_pct, 2) if overlap_pct is not None else None,
            "wav2vec2": {
                "wer_pct": round(w2v_res.wer * 100, 2),
                "substitutions": w2v_res.substitutions,
                "deletions": w2v_res.deletions,
                "insertions": w2v_res.insertions,
                "time_sec": round(w2v_sec, 1),
            },
            "whisper_base": {
                "wer_pct": round(whisp_res.wer * 100, 2),
                "substitutions": whisp_res.substitutions,
                "deletions": whisp_res.deletions,
                "insertions": whisp_res.insertions,
                "time_sec": round(whisp_sec, 1),
            },
        }
        rows.append(row)
        print(
            f"  Wav2Vec2:     {row['wav2vec2']['wer_pct']:.2f}% WER ({w2v_sec:.1f}s) "
            f"[S={w2v_res.substitutions} D={w2v_res.deletions} I={w2v_res.insertions}]",
            flush=True,
        )
        print(
            f"  Whisper-base: {row['whisper_base']['wer_pct']:.2f}% WER ({whisp_sec:.1f}s) "
            f"[S={whisp_res.substitutions} D={whisp_res.deletions} I={whisp_res.insertions}]",
            flush=True,
        )

    overall_w2v = process_words(all_refs, all_w2v)
    overall_whisp = process_words(all_refs, all_whisp)
    summary = {
        "meetings": rows,
        "overall": {
            "total_ref_words": overall_w2v.hits + overall_w2v.substitutions + overall_w2v.deletions,
            "wav2vec2_wer_pct": round(overall_w2v.wer * 100, 2),
            "wav2vec2_time_sec": round(sum(r["wav2vec2"]["time_sec"] for r in rows), 1),
            "wav2vec2_sdi": [overall_w2v.substitutions, overall_w2v.deletions, overall_w2v.insertions],
            "whisper_base_wer_pct": round(overall_whisp.wer * 100, 2),
            "whisper_base_time_sec": round(sum(r["whisper_base"]["time_sec"] for r in rows), 1),
            "whisper_base_sdi": [overall_whisp.substitutions, overall_whisp.deletions, overall_whisp.insertions],
            "macro_wav2vec2_wer_pct": round(sum(r["wav2vec2"]["wer_pct"] for r in rows) / len(rows), 2),
            "macro_whisper_base_wer_pct": round(sum(r["whisper_base"]["wer_pct"] for r in rows) / len(rows), 2),
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n========== OVERALL AMI RESULTS ==========")
    print(f"{'Meeting':<10}{'Dur':>7}{'Words':>8}{'Ovlp%':>8}{'Wav2Vec2':>11}{'Whisper':>10}")
    for r in rows:
        ovlp = f"{r['overlap_pct']:.1f}%" if r["overlap_pct"] is not None else "n/a"
        print(
            f"{r['meeting']:<10}{r['duration_min']:>6.1f}m{r['ref_words']:>8}{ovlp:>8}"
            f"{r['wav2vec2']['wer_pct']:>10.2f}%{r['whisper_base']['wer_pct']:>9.2f}%"
        )
    print("-" * 54)
    print(
        f"{'Pooled':<10}{'':>7}{summary['overall']['total_ref_words']:>8}{'':>8}"
        f"{summary['overall']['wav2vec2_wer_pct']:>10.2f}%"
        f"{summary['overall']['whisper_base_wer_pct']:>9.2f}%"
    )
    print(f"\nSaved JSON report to: {args.output}")


if __name__ == "__main__":
    main()
