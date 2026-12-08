"""Track B: our own text-line recognizer, a CRNN (CNN + BiLSTM + CTC) over our 234 classes.

* Input: an RGB crop resized to 48 px high, width scaled to keep the aspect ratio
  (no squeezing to a fixed width), values (x / 255 - 0.5) / 0.5, padded on the right with 0.
* CNN: 7 conv + BatchNorm + ReLU layers; height 48 -> 1, width / 4, so one CTC step per 4 px.
* Two bidirectional LSTM layers (packed, so right padding never reaches the backward pass),
  then a linear layer to the 234 classes of ``charset.build_charset()`` (index 0 = CTC blank).
* About 4.7M parameters (19 MB in float32, about 5 MB as int8).

``CRNNRecognizer`` reads BGR crops like the other recognizers in ``recognizers.py``, so the
fixed-detector eval (matched CER) and the BSTD word eval can score it the same way.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np

HEIGHT = 48
STRIDE = 4            # input pixels per CTC step
MIN_WIDTH = 16
MAX_WIDTH = 1600      # 33:1 at 48 px; wider crops are squeezed to this
DEFAULT_CONFIG = {"channels": [32, 64, 128, 256, 256], "hidden": 256, "dropout": 0.1}


# ---------- text <-> class ids ----------
class CTCCodec:
    """Characters <-> class ids for CTC; index 0 is the blank."""

    def __init__(self, charset: Sequence[str]):
        self.chars = list(charset)
        self.index = {ch: i for i, ch in enumerate(self.chars) if i > 0}

    def can_encode(self, text: str) -> bool:
        return bool(text) and all(ch in self.index for ch in text)

    def encode(self, text: str) -> list[int]:
        return [self.index[ch] for ch in text]

    def decode(self, ids: Sequence[int]) -> str:
        """Greedy CTC: merge repeats, then drop blanks."""
        out, prev = [], 0
        for i in ids:
            i = int(i)
            if i != prev and i != 0:
                out.append(self.chars[i])
            prev = i
        return "".join(out)


# ---------- images ----------
def resize_crop(img: np.ndarray, height: int = HEIGHT, max_width: int = MAX_WIDTH) -> np.ndarray:
    """H x W x 3 uint8 -> height x W' x 3 uint8, aspect ratio kept (W' clamped)."""
    import cv2
    h, w = img.shape[:2]
    new_w = min(max(int(round(w * height / max(h, 1))), MIN_WIDTH), max_width)
    interp = cv2.INTER_AREA if h > height else cv2.INTER_LINEAR
    return cv2.resize(img, (new_w, height), interpolation=interp)


def batch_tensor(images: Sequence[np.ndarray]):
    """Resized RGB uint8 images -> (float tensor N x 3 x H x W, valid widths), right-padded with 0."""
    import torch
    widths = [im.shape[1] for im in images]
    w_max = -(-max(widths) // STRIDE) * STRIDE
    x = np.zeros((len(images), HEIGHT, w_max, 3), np.float32)
    for k, im in enumerate(images):
        x[k, :, :im.shape[1]] = im.astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous(), widths


def steps_for_width(width: int) -> int:
    """CTC steps the model gives for an input this wide (two 2x2 poolings)."""
    return max(1, (width // 2) // 2)


def model_width(width: int, height: int) -> int:
    """Width of a width x height crop after resize_crop."""
    return min(max(int(round(width * HEIGHT / max(height, 1))), MIN_WIDTH), MAX_WIDTH)


def ctc_steps_needed(ids: Sequence[int]) -> int:
    """Fewest CTC steps that can spell ``ids``: one per label plus a blank between equal neighbours."""
    return len(ids) + sum(1 for a, b in zip(ids, ids[1:]) if a == b)


# ---------- the network ----------
def _build_model(num_classes: int, channels=(32, 64, 128, 256, 256), hidden: int = 256, dropout: float = 0.1):
    import torch
    from torch import nn
    from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

    def conv_bn(cin, cout, kernel=3, padding=1):
        return [nn.Conv2d(cin, cout, kernel, 1, padding, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]

    c1, c2, c3, c4, c5 = channels

    class CRNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.cnn = nn.Sequential(
                *conv_bn(3, c1), nn.MaxPool2d(2, 2),                              # 24 x W/2
                *conv_bn(c1, c2), nn.MaxPool2d(2, 2),                             # 12 x W/4
                *conv_bn(c2, c3), *conv_bn(c3, c3), nn.MaxPool2d((2, 1), (2, 1)),  # 6
                *conv_bn(c3, c4), *conv_bn(c4, c4), nn.MaxPool2d((2, 1), (2, 1)),  # 3
                *conv_bn(c4, c5), *conv_bn(c5, c5, (3, 1), 0),                    # 1 x W/4
            )
            self.rnn = nn.LSTM(c5, hidden, num_layers=2, bidirectional=True, batch_first=True, dropout=dropout)
            self.fc = nn.Linear(2 * hidden, num_classes)

        def forward(self, x, widths: Optional[Sequence[int]] = None):
            """x: N x 3 x 48 x W -> logits N x T x classes (T = W / 4)."""
            if x.shape[2] != HEIGHT:
                raise ValueError(f"input height must be {HEIGHT}, got {x.shape[2]}")
            f = self.cnn(x).squeeze(2).permute(0, 2, 1)  # N x T x C
            t = f.shape[1]
            lengths = [min(t, steps_for_width(w)) for w in widths] if widths is not None else None
            if lengths is not None and min(lengths) < t:
                packed = pack_padded_sequence(f, torch.tensor(lengths), batch_first=True, enforce_sorted=False)
                out, _ = self.rnn(packed)
                out, _ = pad_packed_sequence(out, batch_first=True, total_length=t)
            else:
                out, _ = self.rnn(f)
            return self.fc(out)

    return CRNN()


def build_crnn(num_classes: int, config: Optional[dict] = None):
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    return _build_model(num_classes, tuple(cfg["channels"]), cfg["hidden"], cfg["dropout"])


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters())


# ---------- checkpoints ----------
def save_model(path, model, charset: Sequence[str], config: dict, extra: Optional[dict] = None) -> None:
    """Weights + what is needed to rebuild the model (no optimizer): the file the recognizer loads."""
    import torch
    torch.save({"format": "indian-mirage-crnn-1", "model": model.state_dict(), "charset": list(charset),
                "config": dict(config), "height": HEIGHT, **(extra or {})}, path)


def load_checkpoint(path, device="cpu") -> dict:
    import torch
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:  # torch < 1.13 has no weights_only
        return torch.load(path, map_location=device)


def load_model(path, device="cpu"):
    """(model in eval mode, CTCCodec, checkpoint dict) from a save_model file or a training checkpoint."""
    ckpt = load_checkpoint(path, device)
    model = build_crnn(len(ckpt["charset"]), ckpt["config"])
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), CTCCodec(ckpt["charset"]), ckpt


def greedy_decode(logits, widths: Sequence[int], codec: CTCCodec) -> list[str]:
    ids = logits.argmax(-1).cpu().numpy()
    t = ids.shape[1]
    return [codec.decode(ids[k, :min(t, steps_for_width(w))]) for k, w in enumerate(widths)]


class CRNNRecognizer:
    """Recognizer interface for a Track B checkpoint: BGR crops in, strings out.

    Crops are sorted by width and read in batches of similar width (``batch_size``; 1 reads
    every crop on its own, so its text never depends on the other crops).
    """

    def __init__(self, checkpoint, device: str = "cpu", batch_size: int = 32):
        import torch
        if device.startswith("gpu"):
            device = device.replace("gpu", "cuda")
        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = device
        self.model, self.codec, _ = load_model(checkpoint, device)
        self.batch_size = batch_size
        self.name = f"crnn:{Path(checkpoint).name}"

    @classmethod
    def from_model(cls, model, codec: CTCCodec, device: str = "cpu", batch_size: int = 32, name: str = "crnn"):
        """Wrap a model already in memory (the training script scores each epoch this way)."""
        self = cls.__new__(cls)
        self.model, self.codec, self.device, self.batch_size, self.name = model, codec, device, batch_size, name
        return self

    def __call__(self, crops: list[np.ndarray]) -> list[str]:
        import torch
        images = [resize_crop(np.ascontiguousarray(c[:, :, ::-1])) if c is not None and c.size else None
                  for c in crops]
        texts = [""] * len(crops)
        order = sorted((i for i, im in enumerate(images) if im is not None), key=lambda i: images[i].shape[1])
        with torch.inference_mode():
            for n in range(0, len(order), self.batch_size):
                idx = order[n:n + self.batch_size]
                x, widths = batch_tensor([images[i] for i in idx])
                logits = self.model(x.to(self.device), widths)
                for i, text in zip(idx, greedy_decode(logits, widths, self.codec)):
                    texts[i] = text
        return texts
