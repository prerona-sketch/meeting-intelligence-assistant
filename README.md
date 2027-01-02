# Meeting Intelligence Assistant

An audio-processing project that combines automatic speech recognition, voice activity detection, and speaker diarization to generate speaker-labelled transcripts from audio recordings.

## Features

- **Speech Recognition:** Uses Wav2Vec2 (Base 960h) by default, with an optional Whisper-base mode for noisy audio in the Streamlit web app.
- **Voice Activity Detection:** Uses Silero VAD to identify speech regions and timestamps.
- **Speaker Diarization:** Uses pyannote.audio to identify speaker turns and assign speaker labels.
- **Integrated Pipeline:** Combines diarization, VAD, and ASR into a single audio-processing workflow, splitting multi-speaker VAD segments at speaker-turn boundaries.
- **Web Interface:** Includes a Streamlit app (`app.py`) for uploading recordings (up to 2 minutes), switching between Normal (Wav2Vec2) and Noisy (Whisper-base) modes, and downloading CSV/JSON transcripts.
- **Evaluation:** Includes WER, synthetic noise robustness, and DER evaluation. Achieved 2.91% WER on 500 LibriSpeech recordings, 8.21% DER on a controlled three-speaker test and 18.75% DER on a full AMI meeting (ES2004a).
- **Transcript Export:** Saves timestamped, speaker-labelled transcripts in both JSON and CSV formats.
## Architecture

```text
Audio Input
    |
    v
Speech Activity Detection (Silero VAD)
    |
    v
Speaker Diarization (pyannote.audio)
    |
    v
Speech Recognition (Wav2Vec2)
    |
    v
Speaker-labelled Transcript
```

Single-speaker VAD segments are kept intact to avoid clipping word boundaries. When multiple speakers talk inside a single VAD segment, the segment is split along the diarization turn boundaries; simultaneous overlapping speech is labelled with all active speakers joined by ` + ` (for example, `SPEAKER_00 + SPEAKER_01`) instead of assigning all words to one speaker.

## Tech Stack

- Python
- PyTorch
- Hugging Face Transformers
- Wav2Vec2
- Whisper-base (optional noisy-audio mode in `app.py`)
- Silero VAD
- pyannote.audio
- Streamlit
- Librosa
- NumPy
- SoundFile
- jiwer

## Project Structure

```text
meeting-intelligence-assistant/
|-- models/
|   |-- wav2vec_asr.py
|   |-- vad.py
|   |-- diarization.py
|-- evaluation/
|   |-- evaluate_dataset.py
|   |-- evaluate_vad.py
|   |-- noise_robustness.py
|   |-- wer.py
|   |-- evaluate_der.py
|   |-- evaluate_ami_der.py
|   |-- evaluate_ami_full.py
|   |-- evaluate_pipeline_wer.py
|   |-- compare_models.py
|   |-- compare_ami_wer.py
|-- data/
|   |-- raw/
|   |-- processed/
|-- app.py
|-- meeting_pipeline.py
|-- create_multispeaker_test.py
|-- tests/
|   |-- test_pipeline_logic.py
|-- test_asr.py
|-- test_vad.py
|-- test_vad_asr.py
|-- test_diarization.py
|-- requirements.txt
|-- LICENSE
|-- README.md
```

## Dataset

Experiments were conducted using the LibriSpeech dev-clean dataset. Meeting diarization was evaluated on the AMI corpus.

The dataset and generated audio files are not included in this repository.

## Experiments and Results

### Speech Recognition

- WER: **2.91%** on the first 500 sorted LibriSpeech dev-clean recordings.

### Synthetic Noise Robustness

Evaluated ASR performance using clean audio and artificially added Gaussian noise.

| Condition | WER |
|---|---:|
| Clean | 5.36% |
| 20 dB SNR | 6.47% |
| 10 dB SNR | 23.21% |
| 5 dB SNR | 73.21% |

The results show that recognition error increases as synthetic noise becomes stronger.

### Wav2Vec2 vs Whisper-base in Noise

Both models transcribed the same 120 LibriSpeech dev-clean clips (up to 3 per speaker), with the same synthetic Gaussian noise (`evaluation/compare_models.py`).

| Condition | Wav2Vec2 WER | Whisper-base WER |
|---|---:|---:|
| Clean | **2.87%** | 4.50% |
| 20 dB SNR | **3.72%** | 4.85% |
| 10 dB SNR | 28.07% | **11.08%** |
| 5 dB SNR | 70.02% | **19.43%** |

Wav2Vec2 did better on clean and lightly noisy audio; Whisper-base did much better in heavy noise. Whisper-base is integrated into the Streamlit web app (`app.py`) as the **Noisy (Whisper-base)** mode; the CLI pipeline (`meeting_pipeline.py`) still uses Wav2Vec2.

### Wav2Vec2 vs Whisper-base on Real AMI Meetings

Evaluated both models on 4 diverse meetings from the official AMI test split (`Mix-Headset.wav`, 92.3 minutes / 14,993 normalized reference words total) using `evaluation/compare_ami_wer.py`. Both models transcribed the **exact same packed Silero VAD chunks** (consecutive VAD segments merged up to 30 seconds for Whisper's window), and both manual references (`ami_public_manual_1.6.2` `*.words.xml`, ordered by start time) and hypotheses were normalized with Whisper's `EnglishTextNormalizer`. Overlap percentage is computed from the `ami_setup` word-level RTTMs (`%` of speech time with 2+ simultaneous speakers).

| Meeting | Duration | Ref Words | Overlap | Wav2Vec2 WER (CPU Time) | Whisper-base WER (CPU Time) |
|---|---:|---:|---:|---:|---:|
| ES2004a | 17.5 min | 2,676 | 15.8% | 43.50% (249.1s) | **24.89%** (148.6s) |
| IS1009a | 14.0 min | 1,951 | 13.6% | 42.13% (190.9s) | **25.37%** (104.9s) |
| TS3003a | 25.1 min | 2,520 | 4.6% | 38.49% (312.5s) | **20.60%** (162.3s) |
| EN2002a | 35.7 min | 7,846 | 27.4% | 58.25% (551.3s) | **45.20%** (371.2s) |
| **Pooled** | **92.3 min** | **14,993** | — | **50.20%** (1,303.8s) | **34.86%** (787.0s) |
| **Macro avg** | — | — | — | 45.59% | **29.02%** |

Key takeaways:
- **LibriSpeech reverses on real meetings:** Whisper-base outperformed Wav2Vec2 on every AMI meeting (**15.34 percentage points** lower pooled WER; **16.57 points** lower macro average) and ran **1.66× faster on CPU** (787.0s vs 1,303.8s).
- **Substitutions drop 3×; deletions track overlap:** Across all 4 meetings, Whisper-base cut substitutions from **4,001 → 1,341** while deletions stayed almost identical (**3,243 vs 3,315**), concentrated in high-overlap meetings (`EN2002a` at 27.4% overlap accounts for ~2,200 deletions for both models).
- **Note on comparability:** Because `Mix-Headset.wav` mixes all speakers into one channel and manual word references interleave overlapping speech by start time, these numbers are for controlled Wav2Vec2 vs Whisper-base comparison—not single-speaker AMI leaderboard benchmarks.

### Voice Activity Detection

- Tested on 20 recordings.
- Detected 47 speech segments in total.
- Average detected segments per recording: 2.35.

### Speaker Diarization

#### Controlled LibriSpeech Test

Tested on a controlled recording created by concatenating audio from three different LibriSpeech speakers, with one-second silences between recordings.

- Three distinct speaker labels were detected.
- Achieved 8.21% Diarization Error Rate (DER).
- Processing time: 25.13 seconds, excluding model initialization.
- This test evaluates speaker-turn detection on concatenated speech, not natural overlapping conversation.

#### AMI Meeting Recording

Evaluated the pyannote diarization model on the ES2002a meeting recording from the AMI corpus.

- Reference speakers: 4.
- Predicted speakers: 4.
- Reference segments: 236.
- Predicted segments: 355.
- Achieved 9.60% DER on regions covered by the word-level reference annotations.
- Diarization inference time: 1045.36 seconds, excluding model initialization.

Note: The AMI evaluation uses only regions covered by the available word-level RTTM annotations, not the entire meeting timeline, so false alarms outside those regions are not counted. The result should not be interpreted as full-recording DER.

- ES2004a with full segment annotations and official UEM: **18.75% DER** (`evaluation/evaluate_ami_full.py`). The 9.60% ES2002a figure scored only word-annotated regions, so the two are not comparable.

### Integrated Pipeline

Successfully integrated Silero VAD, Wav2Vec2 ASR, and pyannote speaker diarization into one executable pipeline.

Tested on a LibriSpeech recording, producing a timestamped, speaker-labelled transcript.

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/prerona-sketch/meeting-intelligence-assistant.git
cd meeting-intelligence-assistant
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
```

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download LibriSpeech dev-clean

Download and extract the LibriSpeech dev-clean dataset, then place it under:

```text
data/raw/LibriSpeech/dev-clean/
```

### 5. Configure Hugging Face access

The pyannote speaker diarization model requires access to the gated model:

`pyannote/speaker-diarization-community-1`

Accept its model conditions on Hugging Face and authenticate locally using:

```bash
hf auth login
```

Never commit your Hugging Face access token.

Download the required models into the project folder:

```powershell
hf download facebook/wav2vec2-base-960h --local-dir wav2vec2-base-960h --exclude "*.h5"
hf download pyannote/speaker-diarization-community-1 --local-dir pyannote-community-1
# Needed for the Streamlit noisy-audio mode (app.py) and evaluation/compare_models.py
hf download openai/whisper-base --local-dir whisper-base --include "*.json" --include "*.txt" --include "model.safetensors"
```

### 6. Run the pipeline

CLI:

```bash
python meeting_pipeline.py "data/raw/LibriSpeech/dev-clean/1272/128104/1272-128104-0000.flac"
# Or transcribe diarization turns directly instead of speaker-split VAD segments:
python meeting_pipeline.py --segmentation turns "path/to/audio.wav"
```

Web interface (Streamlit):

```bash
streamlit run app.py
```

## Current Limitations and Future Work

- Consider making Whisper-base the default ASR model for meetings (given the AMI WER and speed results above).
- Improve transcript punctuation and sentence reconstruction.
- Evaluate on more AMI meetings with full annotations (`evaluation/evaluate_ami_full.py`).
- Compare end-to-end WER of VAD and speaker-turn segmentation (`evaluation/evaluate_pipeline_wer.py`).
- Investigate overlapping speech, accents, and real-world background noise.
- Integrate an instruction-tuned language model for meeting summaries and action-item extraction.

## Notes

The reported metrics are from specific subsets and controlled experiments, not benchmarks on the complete LibriSpeech dataset or real-world meeting recordings.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.