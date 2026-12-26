"""WER of a pipeline transcript against the AMI manual word annotations.

Usage: python evaluation/evaluate_pipeline_wer.py TRANSCRIPT.json WORDS_DIR ES2002a
Words are ordered by time, so overlapping speech raises the WER. Compare runs
made with the same reference and do not treat it as a benchmark figure.
"""
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from jiwer import wer


def normalize(text):
    return " ".join(re.sub(r"[^a-z' ]", " ", text.lower()).split())


def load_reference(words_dir, meeting):
    words = []
    for path in sorted(Path(words_dir).glob(f"{meeting}.*.words.xml")):
        for node in ET.parse(path).getroot():
            if (node.tag == "w" and node.text and node.get("starttime")
                    and not node.get("punc")):
                words.append((float(node.get("starttime")), node.text))
    if not words:
        raise FileNotFoundError(f"No words found for {meeting} in {words_dir}")
    return normalize(" ".join(word for _, word in sorted(words)))


if __name__ == "__main__":
    transcript, words_dir, meeting = sys.argv[1:4]
    segments = json.loads(Path(transcript).read_text(encoding="utf-8"))
    hypothesis = normalize(" ".join(segment["text"] for segment in segments))
    print(f"WER: {wer(load_reference(words_dir, meeting), hypothesis) * 100:.2f}%")
