"""OCR metrics: character error rate (CER) and word error rate (WER).

CER = (substitutions + deletions + insertions) / number of reference characters.
Characters here are Unicode code points, so a matra or a halant counts as one
character. That is the usual convention for Indic OCR papers and benchmarks.

Use ``CorpusScore`` for a whole test set: it sums edits and lengths over all
samples (micro-average), which is what benchmarks report. Averaging per-image
CER instead lets a few short images swing the number.

CER and WER punish reading order. On a street photo two boards side by side
can be read left-then-right or right-then-left and both are fine, so we also
report an order-independent "bag of words" score: words are matched as a
multiset, ignoring order. Recall = matched / reference words, precision =
matched / predicted words, F1 = their harmonic mean.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence


def levenshtein(a: Sequence, b: Sequence) -> int:
    """Edit distance between two sequences (strings or token lists)."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, item_a in enumerate(a, start=1):
        current = [i]
        for j, item_b in enumerate(b, start=1):
            cost = 0 if item_a == item_b else 1
            current.append(min(previous[j] + 1,          # deletion
                               current[j - 1] + 1,       # insertion
                               previous[j - 1] + cost))  # substitution
        previous = current
    return previous[-1]


def cer(reference: str, hypothesis: str) -> float:
    """Character error rate for one sample. Can exceed 1.0 if the model babbles."""
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return levenshtein(reference, hypothesis) / len(reference)


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate for one sample (words split on whitespace)."""
    ref_words, hyp_words = reference.split(), hypothesis.split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return levenshtein(ref_words, hyp_words) / len(ref_words)


def word_bag_matches(reference: str, hypothesis: str) -> tuple[int, int, int]:
    """Order-independent word overlap: (matched, reference words, predicted words).

    Each reference word can be matched at most as many times as it appears.
    """
    ref_words, hyp_words = reference.split(), hypothesis.split()
    matched = sum((Counter(ref_words) & Counter(hyp_words)).values())
    return matched, len(ref_words), len(hyp_words)


def _f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def word_bag_f1(reference: str, hypothesis: str) -> float:
    """F1 of the order-independent word overlap for one sample."""
    matched, n_ref, n_hyp = word_bag_matches(reference, hypothesis)
    if not n_ref and not n_hyp:
        return 1.0
    precision = matched / n_hyp if n_hyp else 0.0
    recall = matched / n_ref if n_ref else 0.0
    return _f1(precision, recall)


@dataclass
class CorpusScore:
    """Accumulates edits over a test set and reports micro-averaged CER/WER."""

    char_edits: int = 0
    char_total: int = 0
    word_edits: int = 0
    word_total: int = 0
    samples: int = 0
    exact_matches: int = 0
    bag_matched: int = 0
    bag_predicted: int = 0
    _per_sample: list = field(default_factory=list, repr=False)

    def add(self, reference: str, hypothesis: str) -> None:
        c_edits = levenshtein(reference, hypothesis)
        ref_words, hyp_words = reference.split(), hypothesis.split()
        w_edits = levenshtein(ref_words, hyp_words)
        matched, _, _ = word_bag_matches(reference, hypothesis)
        self.char_edits += c_edits
        self.char_total += len(reference)
        self.word_edits += w_edits
        self.word_total += len(ref_words)
        self.bag_matched += matched
        self.bag_predicted += len(hyp_words)
        self.samples += 1
        self.exact_matches += int(reference == hypothesis)

    @property
    def cer(self) -> float:
        return self.char_edits / self.char_total if self.char_total else 0.0

    @property
    def wer(self) -> float:
        return self.word_edits / self.word_total if self.word_total else 0.0

    @property
    def word_accuracy(self) -> float:
        """1 - WER, floored at 0. Handy for comparing with papers that report accuracy."""
        return max(0.0, 1.0 - self.wer)

    @property
    def bag_recall(self) -> float:
        """Share of reference words found anywhere in the prediction (order ignored)."""
        return self.bag_matched / self.word_total if self.word_total else 0.0

    @property
    def bag_precision(self) -> float:
        """Share of predicted words that are in the reference (order ignored)."""
        return self.bag_matched / self.bag_predicted if self.bag_predicted else 0.0

    @property
    def bag_f1(self) -> float:
        return _f1(self.bag_precision, self.bag_recall)

    def summary(self) -> dict:
        return {
            "samples": self.samples,
            "cer": round(self.cer, 4),
            "wer": round(self.wer, 4),
            "word_accuracy": round(self.word_accuracy, 4),
            "bag_recall": round(self.bag_recall, 4),
            "bag_precision": round(self.bag_precision, 4),
            "bag_f1": round(self.bag_f1, 4),
            "exact_match_rate": round(self.exact_matches / self.samples, 4) if self.samples else 0.0,
            "ref_chars": self.char_total,
            "ref_words": self.word_total,
        }
