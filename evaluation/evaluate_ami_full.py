"""DER over several AMI meetings using full segment RTTMs and official UEMs.

Get references from https://github.com/BUTSpeechFIT/AMI-diarization-setup
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pyannote.core import Annotation, Segment
from pyannote.database.util import load_rttm, load_uem
from pyannote.metrics.diarization import DiarizationErrorRate

from models.diarization import SpeakerDiarizer

parser = argparse.ArgumentParser()
parser.add_argument("meetings", nargs="+", help="e.g. ES2004a IS1009a")
parser.add_argument("--audio-dir", type=Path, default=Path("data/raw"))
parser.add_argument("--rttm-dir", type=Path, required=True)
parser.add_argument("--uem-dir", type=Path, required=True)
args = parser.parse_args()

diarizer = SpeakerDiarizer()
metric = DiarizationErrorRate()

for meeting in args.meetings:
    reference = load_rttm(args.rttm_dir / f"{meeting}.rttm")[meeting]
    uem = load_uem(args.uem_dir / f"{meeting}.uem")[meeting]
    turns = diarizer.diarize(str(args.audio_dir / f"{meeting}.Mix-Headset.wav"))
    hypothesis = Annotation(uri=meeting)
    for index, turn in enumerate(turns):
        hypothesis[Segment(turn["start"], turn["end"]), index] = turn["speaker"]

    print(f"{meeting}: DER = {metric(reference, hypothesis, uem=uem) * 100:.2f}%")

print(f"Overall DER = {abs(metric) * 100:.2f}%")
