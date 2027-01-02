"""Web interface for the pipeline. Run: streamlit run app.py"""
import csv
import io
import json
import tempfile
from pathlib import Path

import librosa
import streamlit as st
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from meeting_pipeline import MeetingPipeline

MAX_SECONDS = 120  # keeps memory use manageable on a laptop


@st.cache_resource(show_spinner="Loading models...")
def load_pipeline():
    return MeetingPipeline()


@st.cache_resource(show_spinner="Loading Whisper...")
def load_whisper():
    processor = WhisperProcessor.from_pretrained("./whisper-base")
    model = WhisperForConditionalGeneration.from_pretrained("./whisper-base")
    return processor, model.eval()


def whisper_transcribe(audio):
    processor, model = load_whisper()
    texts = []
    # Whisper takes at most 30 seconds at a time
    for start in range(0, len(audio), 30 * 16000):
        features = processor(
            audio[start:start + 30 * 16000],
            sampling_rate=16000, return_tensors="pt"
        ).input_features
        ids = model.generate(features, language="en", task="transcribe")
        texts.append(processor.batch_decode(ids, skip_special_tokens=True)[0].strip())
    return " ".join(texts).strip()


st.title("Meeting Intelligence Assistant")
st.write("Upload a recording to get a speaker-labelled transcript.")

upload = st.file_uploader("Audio file (up to 2 minutes)", type=["wav", "mp3", "flac"])
mode = st.radio("Audio quality", ["Normal (Wav2Vec2)", "Noisy (Whisper-base)"])

if upload and st.button("Transcribe"):
    st.session_state.pop("results", None)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"audio{Path(upload.name).suffix.lower()}"
        path.write_bytes(upload.getvalue())
        try:
            if librosa.get_duration(path=path) > MAX_SECONDS:
                st.error("Please upload a recording of 2 minutes or less.")
            else:
                with st.spinner("Transcribing..."):
                    st.session_state.results = load_pipeline().process(
                        str(path),
                        transcribe=whisper_transcribe if mode.startswith("Noisy") else None,
                    )
                st.session_state.name = Path(upload.name).stem
        except Exception as error:
            st.error(f"Could not process this file: {error}")

if "results" in st.session_state:
    results = st.session_state.results
    name = st.session_state.name
    if not results:
        st.warning("No speech was found.")
    else:
        st.subheader(f"Transcript: {name}")
        for row in results:
            st.markdown(f"**{row['speaker']}** ({row['start']:.1f}s to {row['end']:.1f}s)")
            st.text(row["text"])

        table = io.StringIO()
        writer = csv.DictWriter(table, fieldnames=["start", "end", "speaker", "text"])
        writer.writeheader()
        writer.writerows(results)
        st.download_button("Download CSV", table.getvalue(), f"{name}.csv", "text/csv")
        st.download_button("Download JSON", json.dumps(results, indent=4),
                           f"{name}.json", "application/json")
