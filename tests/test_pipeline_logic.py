"""Unit tests for speaker-segment alignment and Streamlit state handling."""
import importlib
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_meeting_pipeline():
    stubs = {}
    for name in (
        "librosa",
        "torch",
        "models.vad",
        "models.wav2vec_asr",
        "models.diarization",
    ):
        if name not in sys.modules:
            mod = types.ModuleType(name)
            if name == "models.vad":
                mod.VoiceActivityDetector = object
            elif name == "models.wav2vec_asr":
                mod.Wav2Vec2ASR = object
            elif name == "models.diarization":
                mod.SpeakerDiarizer = object
            stubs[name] = mod

    with mock.patch.dict(sys.modules, stubs):
        sys.modules.pop("meeting_pipeline", None)
        return importlib.import_module("meeting_pipeline")


class AlignVadWithSpeakersTests(unittest.TestCase):
    def setUp(self):
        self.mp = _load_meeting_pipeline()

    def test_no_speakers_returns_unknown(self):
        vad = [{"start": 0.0, "end": 3.0}]
        self.assertEqual(
            self.mp.align_vad_with_speakers(vad, []),
            [{"start": 0.0, "end": 3.0, "speaker": "UNKNOWN"}],
        )

    def test_single_speaker_keeps_full_vad_span(self):
        vad = [{"start": 0.0, "end": 3.0}]
        turns = [{"start": 0.25, "end": 2.8, "speaker": "SPEAKER_00"}]
        self.assertEqual(
            self.mp.align_vad_with_speakers(vad, turns),
            [{"start": 0.0, "end": 3.0, "speaker": "SPEAKER_00"}],
        )

    def test_two_sequential_speakers_split_segment(self):
        vad = [{"start": 0.0, "end": 5.0}]
        turns = [
            {"start": 0.0, "end": 2.5, "speaker": "SPEAKER_00"},
            {"start": 2.5, "end": 5.0, "speaker": "SPEAKER_01"},
        ]
        self.assertEqual(
            self.mp.align_vad_with_speakers(vad, turns),
            [
                {"start": 0.0, "end": 2.5, "speaker": "SPEAKER_00"},
                {"start": 2.5, "end": 5.0, "speaker": "SPEAKER_01"},
            ],
        )

    def test_tiny_overlap_jitter_is_dropped(self):
        vad = [{"start": 0.0, "end": 4.0}]
        turns = [
            {"start": 0.0, "end": 2.05, "speaker": "SPEAKER_00"},
            {"start": 2.0, "end": 4.0, "speaker": "SPEAKER_01"},
        ]
        self.assertEqual(
            self.mp.align_vad_with_speakers(vad, turns),
            [
                {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"},
                {"start": 2.05, "end": 4.0, "speaker": "SPEAKER_01"},
            ],
        )

    def test_real_overlap_labels_all_active_speakers(self):
        vad = [{"start": 0.0, "end": 4.0}]
        turns = [
            {"start": 0.0, "end": 2.1, "speaker": "SPEAKER_01"},
            {"start": 1.9, "end": 4.0, "speaker": "SPEAKER_00"},
        ]
        self.assertEqual(
            self.mp.align_vad_with_speakers(vad, turns),
            [
                {"start": 0.0, "end": 1.9, "speaker": "SPEAKER_01"},
                {"start": 1.9, "end": 2.1, "speaker": "SPEAKER_00 + SPEAKER_01"},
                {"start": 2.1, "end": 4.0, "speaker": "SPEAKER_00"},
            ],
        )

    def test_long_unlabelled_gap_kept_as_unknown(self):
        vad = [{"start": 0.0, "end": 5.0}]
        turns = [
            {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"},
            {"start": 3.0, "end": 5.0, "speaker": "SPEAKER_01"},
        ]
        self.assertEqual(
            self.mp.align_vad_with_speakers(vad, turns),
            [
                {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"},
                {"start": 2.0, "end": 3.0, "speaker": "UNKNOWN"},
                {"start": 3.0, "end": 5.0, "speaker": "SPEAKER_01"},
            ],
        )

    def test_very_short_multi_speaker_segment_never_picks_one_speaker(self):
        vad = [{"start": 0.0, "end": 0.35}]
        turns = [
            {"start": 0.0, "end": 0.18, "speaker": "SPEAKER_00"},
            {"start": 0.18, "end": 0.35, "speaker": "SPEAKER_01"},
        ]
        self.assertEqual(
            self.mp.align_vad_with_speakers(vad, turns),
            [{"start": 0.0, "end": 0.35, "speaker": "SPEAKER_00 + SPEAKER_01"}],
        )

    def test_process_skips_vad_in_turns_mode_and_uses_split_segments_in_vad_mode(self):
        pipeline = object.__new__(self.mp.MeetingPipeline)
        pipeline.vad = mock.Mock()
        pipeline.vad.detect_speech.return_value = [{"start": 0.0, "end": 4.0}]
        pipeline.diarizer = mock.Mock()
        pipeline.diarizer.diarize.return_value = [
            {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"},
            {"start": 2.0, "end": 4.0, "speaker": "SPEAKER_01"},
        ]

        fake_audio = [0.0] * (4 * 16000)
        with mock.patch.object(self.mp.librosa, "load", return_value=(fake_audio, 16000), create=True):
            vad_results = pipeline.process("dummy.wav", segmentation="vad", transcribe=lambda chunk: f"{len(chunk)}")
            self.assertEqual(pipeline.vad.detect_speech.call_count, 1)
            self.assertEqual([r["speaker"] for r in vad_results], ["SPEAKER_00", "SPEAKER_01"])

            pipeline.vad.detect_speech.reset_mock()
            turn_results = pipeline.process("dummy.wav", segmentation="turns", transcribe=lambda chunk: f"{len(chunk)}")
            pipeline.vad.detect_speech.assert_not_called()
            self.assertEqual([r["speaker"] for r in turn_results], ["SPEAKER_00", "SPEAKER_01"])

    def test_turns_to_segments_merges_and_splits(self):
        turns = [
            {"start": 0.0, "end": 20.0, "speaker": "SPEAKER_00"},
            {"start": 20.3, "end": 40.0, "speaker": "SPEAKER_00"},
        ]
        segments = self.mp.turns_to_segments(turns)
        self.assertEqual(
            segments,
            [
                {"start": 0.0, "end": 30.0, "speaker": "SPEAKER_00"},
                {"start": 30.0, "end": 40.0, "speaker": "SPEAKER_00"},
            ],
        )


class FakeUpload:
    def __init__(self, file_id, name, size, data=b"audio"):
        self.file_id = file_id
        self.name = name
        self.size = size
        self._data = data

    def getvalue(self):
        return self._data


class SessionState(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value

    def __delattr__(self, name):
        del self[name]


class FakeStreamlit(types.ModuleType):
    def __init__(self):
        super().__init__("streamlit")
        self.session_state = SessionState()
        self.upload = None
        self.mode = "Normal (Wav2Vec2)"
        self.clicked_transcribe = False
        self.rendered_subheaders = []
        self.rendered_captions = []
        self.rendered_texts = []
        self.rendered_errors = []

    def cache_resource(self, **kwargs):
        return lambda fn: fn

    def title(self, text):
        pass

    def write(self, text):
        pass

    def file_uploader(self, label, type=None, on_change=None):
        return self.upload

    def radio(self, label, options, on_change=None):
        return self.mode

    def button(self, label):
        return self.clicked_transcribe if label == "Transcribe" else False

    def spinner(self, text):
        class _Ctx:
            def __enter__(self):
                return None

            def __exit__(self, *args):
                return False

        return _Ctx()

    def subheader(self, text):
        self.rendered_subheaders.append(text)

    def caption(self, text):
        self.rendered_captions.append(text)

    def markdown(self, text):
        pass

    def text(self, text):
        self.rendered_texts.append(text)

    def warning(self, text):
        pass

    def error(self, text):
        self.rendered_errors.append(text)

    def download_button(self, *args, **kwargs):
        pass


class StreamlitStaleStateTests(unittest.TestCase):
    def _run_app(self, fake_st, process_result=None):
        fake_st.rendered_subheaders.clear()
        fake_st.rendered_captions.clear()
        fake_st.rendered_texts.clear()
        fake_st.rendered_errors.clear()

        fake_librosa = types.ModuleType("librosa")
        fake_librosa.get_duration = lambda path: 5.0

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.WhisperForConditionalGeneration = object
        fake_transformers.WhisperProcessor = object

        fake_mp = types.ModuleType("meeting_pipeline")

        class _FakePipeline:
            def process(self, path, transcribe=None):
                return process_result if process_result is not None else []

        fake_mp.MeetingPipeline = _FakePipeline

        stubs = {
            "streamlit": fake_st,
            "librosa": fake_librosa,
            "transformers": fake_transformers,
            "meeting_pipeline": fake_mp,
        }
        with mock.patch.dict(sys.modules, stubs):
            sys.modules.pop("app", None)
            importlib.import_module("app")

    def test_stale_transcript_cleared_on_file_or_mode_change(self):
        fake_st = FakeStreamlit()
        fake_st.upload = FakeUpload("id-1", "a.wav", 100)
        fake_st.mode = "Normal (Wav2Vec2)"
        fake_st.clicked_transcribe = True

        self._run_app(
            fake_st,
            process_result=[{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "text": "Hello."}],
        )
        self.assertEqual(fake_st.rendered_errors, [])
        self.assertIn("results", fake_st.session_state)
        self.assertEqual(fake_st.rendered_subheaders, ["Transcript: a"])
        self.assertEqual(fake_st.rendered_captions, ["Transcribed with: Normal (Wav2Vec2)"])

        # Changing mode without clicking Transcribe clears old transcript
        fake_st.clicked_transcribe = False
        fake_st.mode = "Noisy (Whisper-base)"
        self._run_app(fake_st)
        self.assertNotIn("results", fake_st.session_state)
        self.assertEqual(fake_st.rendered_subheaders, [])

        # Re-run to produce results, then replace with another file of same name/size
        fake_st.clicked_transcribe = True
        self._run_app(
            fake_st,
            process_result=[{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "text": "Noisy hello."}],
        )
        self.assertIn("results", fake_st.session_state)

        fake_st.clicked_transcribe = False
        fake_st.upload = FakeUpload("id-2", "a.wav", 100)
        self._run_app(fake_st)
        self.assertNotIn("results", fake_st.session_state)
        self.assertEqual(fake_st.rendered_subheaders, [])

        # Re-run then clear upload completely
        fake_st.clicked_transcribe = True
        self._run_app(
            fake_st,
            process_result=[{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "text": "Second file."}],
        )
        self.assertIn("results", fake_st.session_state)

        fake_st.clicked_transcribe = False
        fake_st.upload = None
        self._run_app(fake_st)
        self.assertNotIn("results", fake_st.session_state)
        self.assertEqual(fake_st.rendered_subheaders, [])


if __name__ == "__main__":
    unittest.main()
