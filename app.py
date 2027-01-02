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


def clear_results():
    for key in ("results", "name", "mode", "selection_key"):
        st.session_state.pop(key, None)


def get_selection_key(upload, mode):
    if upload is None:
        return None
    return (getattr(upload, "file_id", None), upload.name, upload.size, mode)


st.title("Meeting Intelligence Assistant")
st.write("Upload a recording to get a speaker-labelled transcript.")

upload = st.file_uploader(
    "Audio file (up to 2 minutes)",
    type=["wav", "mp3", "flac"],
    on_change=clear_results,
)
mode = st.radio(
    "Audio quality",
    ["Normal (Wav2Vec2)", "Noisy (Whisper-base)"],
    on_change=clear_results,
)

current_key = get_selection_key(upload, mode)
if st.session_state.get("selection_key") != current_key:
    clear_results()

if upload and st.button("Transcribe"):
    clear_results()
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
                st.session_state.mode = mode
                st.session_state.selection_key = current_key
        except Exception as error:
            clear_results()
            st.error(f"Could not process this file: {error}")

if "results" in st.session_state and st.session_state.get("selection_key") == current_key:
    results = st.session_state.results
    name = st.session_state.name
    if not results:
        st.warning("No speech was found.")
    else:
        st.subheader(f"Transcript: {name}")
        st.caption(f"Transcribed with: {st.session_state.mode}")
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
