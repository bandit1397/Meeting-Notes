"""Evaluation metrics.

Korean ASR is scored with CER (character error rate) rather than WER, because
spacing in Korean is inconsistent and would dominate WER.
"""

from __future__ import annotations

import re
import unicodedata

_PUNCT_SPACE = re.compile(r"[\s\W_]+", re.UNICODE)


def normalize_ko(text: str) -> str:
    """NFC-normalize, lowercase, and drop whitespace and punctuation."""
    text = unicodedata.normalize("NFC", text).lower()
    return _PUNCT_SPACE.sub("", text)


def edit_distance(ref: str, hyp: str) -> int:
    """Levenshtein distance between two sequences (O(len(hyp)) memory)."""
    if len(ref) < len(hyp):
        ref, hyp = hyp, ref
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def cer(reference: str, hypothesis: str, normalize: bool = True) -> float:
    """Character error rate = edits / len(reference)."""
    if normalize:
        reference, hypothesis = normalize_ko(reference), normalize_ko(hypothesis)
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return edit_distance(reference, hypothesis) / len(reference)
