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

Plain CER also punishes text that is in the photo but not in the label (small
print, a poster in the background). For street photos the headline number is
therefore the *matched CER*: every labelled line is compared with the stretch
of predicted words that matches it best, and predicted words that match no
labelled line are ignored (bag precision shows how much extra text there was).
See ``matched_line_edits``.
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


def _prefix_edit_distances(reference: str, text: str) -> list[int]:
    """[levenshtein(reference, text[:j]) for j in 0..len(text)] in one DP pass."""
    previous = list(range(len(reference) + 1))  # reference[:i] vs text[:0]
    out = [len(reference)]
    for j, char in enumerate(text, start=1):
        current = [j]
        for i, ref_char in enumerate(reference, start=1):
            current.append(min(previous[i] + 1,                          # extra char in text
                               current[i - 1] + 1,                       # char missing from text
                               previous[i - 1] + (ref_char != char)))    # substitution / match
        previous = current
        out.append(previous[-1])
    return out


def matched_line_edits(ref_lines: Sequence[str], hypothesis: str) -> tuple[int, int]:
    """Edits and reference characters for the line-level *matched CER*.

    Every labelled line is compared with every window of consecutive predicted
    words that is shorter than twice the line (a longer window cannot beat "read
    nothing"). Any number of words is allowed, so lines whose words the model
    merged ("मेहोगा") or dropped still find their match. Lines and windows are
    paired one-to-one, greedily: the best-matching (line, window) pairs are taken
    first, and a predicted word can belong to one line only. A line with no window
    that beats "read nothing" counts as fully missed (edits = its length).
    Predicted words outside every chosen window are ignored.

    Returns (edits, characters); matched CER = edits / characters. Characters are
    summed per line, so the spaces between lines are not counted.
    """
    lines = [line for line in ref_lines if line]
    hyp_words = hypothesis.split()
    missed = [len(line) for line in lines]
    candidates = []  # (edits / length, edits, line index, first word, end word)
    for li, line in enumerate(lines):
        for start in range(len(hyp_words)):
            # windows hyp_words[start:end] end where a word ends inside this text
            text, word_ends = "", []
            for word in hyp_words[start:]:
                length = len(text) + (1 if text else 0) + len(word)
                if length >= 2 * len(line):
                    break  # longer windows only get worse
                text = f"{text} {word}" if text else word
                word_ends.append(len(text))
            if not word_ends:
                continue
            distances = _prefix_edit_distances(line, text)
            for n_words, end_char in enumerate(word_ends, start=1):
                edits = distances[end_char]
                if edits < len(line):
                    candidates.append((edits / len(line), edits, li, start, start + n_words))
    candidates.sort()
    best = list(missed)
    line_done = [False] * len(lines)
    word_used = [False] * len(hyp_words)
    for _, edits, li, start, end in candidates:
        if line_done[li] or any(word_used[start:end]):
            continue
        line_done[li] = True
        best[li] = edits
        for i in range(start, end):
            word_used[i] = True
    return sum(best), sum(missed)


def matched_cer(ref_lines: Sequence[str], hypothesis: str) -> float:
    """Matched CER for one sample (see ``matched_line_edits``)."""
    edits, chars = matched_line_edits(ref_lines, hypothesis)
    if not chars:
        return 0.0
    return edits / chars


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
    matched_edits: int = 0
    matched_chars: int = 0
    _per_sample: list = field(default_factory=list, repr=False)

    def add(self, reference: str, hypothesis: str, ref_lines: Sequence[str] | None = None) -> None:
        """Score one sample. ``ref_lines`` are the label's lines for the matched CER;
        without them the whole reference counts as one line."""
        c_edits = levenshtein(reference, hypothesis)
        ref_words, hyp_words = reference.split(), hypothesis.split()
        w_edits = levenshtein(ref_words, hyp_words)
        matched, _, _ = word_bag_matches(reference, hypothesis)
        m_edits, m_chars = matched_line_edits(ref_lines if ref_lines is not None else [reference], hypothesis)
        self.char_edits += c_edits
        self.char_total += len(reference)
        self.word_edits += w_edits
        self.word_total += len(ref_words)
        self.bag_matched += matched
        self.bag_predicted += len(hyp_words)
        self.matched_edits += m_edits
        self.matched_chars += m_chars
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

    @property
    def matched_cer(self) -> float:
        """Line-level CER with extra (unlabelled) predicted text ignored."""
        return self.matched_edits / self.matched_chars if self.matched_chars else 0.0

    def summary(self) -> dict:
        return {
            "samples": self.samples,
            "matched_cer": round(self.matched_cer, 4),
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
