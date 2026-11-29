# Indian Mirage

**Tiny, offline OCR for Indian languages that runs on budget Android phones.**

Inspired by Cactus Compute's [Mirage](https://cactuscompute.com/blog/mirage) (a 22 MB on-device vision model whose OCR reads Latin script only), Indian Mirage targets the gap for Indic scripts: the smallest and fastest OCR, not the biggest.

v1.0 targets (Hindi + English, Devanagari + Latin):

| Metric | Target |
| --- | --- |
| Model size (detector + recognizer, int8) | < 15 MB |
| Latency, one photo, budget Android phone | < 200 ms |
| Hindi CER on real photos | < 8% |
| Word accuracy vs IndicOCR on the same test set | within 5 points |

## Status

**Phase 0: setup and baseline** (in progress)

- [x] Repo scaffold, CER/WER metrics, Devanagari + Latin charset (233 chars + CTC blank)
- [ ] Peek at the IndicPixel Hindi shard, check charset coverage
- [ ] Collect and label 100 real test photos
- [ ] PaddleOCR baseline on synthetic lines and real photos

Full roadmap: [docs/ROADMAP.md](docs/ROADMAP.md)

## Repo layout

```
src/indian_mirage/
  text.py      NFC normalisation, ZWJ/ZWNJ handling
  charset.py   recognizer classes (CTC blank + Devanagari + Latin + symbols), coverage report
  metrics.py   Levenshtein, CER, WER, corpus (micro-averaged) scores
  layout.py    put OCR boxes in reading order
scripts/
  peek_indicpixel.py    download one IndicPixel shard, save image + .txt pairs, report
  baseline_paddleocr.py run PaddleOCR on a labelled folder, write results.csv + summary.json
  init_labels.py        create empty .txt label files for new photos
notebooks/
  phase0_baseline_kaggle.ipynb   the whole of Phase 0 on Kaggle
data/test_photos/       your real test photos (not committed) + labelling rules
tests/                  pytest suite
```

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                       # 14 tests, no GPU needed

# 1. Synthetic Hindi lines from IndicPixel (one shard = 5,000 samples)
python scripts/peek_indicpixel.py --language hindi --tier Line --n 300 \
    --out data/indicpixel_hindi_lines

# 2. Baseline on those lines
python scripts/baseline_paddleocr.py --images data/indicpixel_hindi_lines \
    --lang hi --ocr-version PP-OCRv5 --out-dir outputs/baseline_synthetic

# 3. Baseline on your real photos
python scripts/init_labels.py data/test_photos   # then type the labels
python scripts/baseline_paddleocr.py --images data/test_photos \
    --lang hi --ocr-version PP-OCRv5 --out-dir outputs/baseline_real
```

PaddleOCR 3.x supports Hindi (`lang="hi"`) with PP-OCRv5 and PP-OCRv3, not PP-OCRv6, so the baseline pins PP-OCRv5.

## Data and licences

| Resource | Use | Licence |
| --- | --- | --- |
| [IndicPixel](https://huggingface.co/datasets/Faizaniqbal/IndicOCR) | Training data: 13.25M synthetic samples, 23 Indic languages | Apache 2.0 |
| [IndicOCR](https://huggingface.co/bodhan-ai/indic-ocr) | Benchmark | Indic Open Model License v1.0 |
| [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) | Phase 0 baseline, pretrained detector | Apache 2.0 |

IndicPixel has no English, so Latin-script training lines will come from synthetic generation in Phase 1.

**Privacy rule:** no real customer or office documents (KYC, cheques, passbooks) anywhere in this repo, in training or in tests.

## Licence

Code: Apache 2.0 (add the LICENSE file from GitHub's licence picker when you create the repo).
