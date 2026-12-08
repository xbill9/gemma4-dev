"""Word error rate on LibriSpeech test-clean (clips <= 30 s), Whisper's English normalizer applied to reference and
hypothesis alike (numbers to digits, spelling variants, punctuation and case removed).
    HF_HOME=<cache with whisper-large-v3-turbo> python3 wer.py      (module: normalize(), wer_counts())
"""
import os
from transformers import WhisperTokenizer
_tok = WhisperTokenizer.from_pretrained("openai/whisper-large-v3-turbo", revision=os.environ.get("WHISPER_REV", "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"))


def normalize(s):
    return _tok.normalize(s or "")


def edits(r, h):  # word-level Levenshtein distance
    prev = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, hw in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rw != hw))
        prev = cur
    return prev[-1]


def wer_counts(ref, hyp):
    r, h = normalize(ref).split(), normalize(hyp).split()
    return edits(r, h), len(r)


if __name__ == "__main__":
    print(normalize("The English forwarded twenty-five baskets, Mr. Smith's colour."), "|", wer_counts("A B C D", "A X C"))
