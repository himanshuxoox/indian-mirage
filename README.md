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
- [x] Own synthetic Hindi line generator (Hindi Wikipedia + Noto Devanagari fonts)
- [x] PaddleOCR baseline on our synthetic lines: CER 1.6%, WER 5.4%, 1.1 s/line on Kaggle CPU (300 lines)
- [x] Real-photo test set: 110 labelled street photos (62 shop boards, 48 road signs), every label checked by hand
- [x] PaddleOCR baseline on the real photos, final labels: **matched CER 19.2%** (shop boards 20.9%, road signs 14.5%), plain CER 61.3%, bag F1 50.5%, 32.9 s/photo on Kaggle CPU
- [ ] IndicPixel/BhartiOCR baseline (gated; access requested)

Full roadmap: [docs/ROADMAP.md](docs/ROADMAP.md)

## Repo layout

```
src/indian_mirage/
  text.py      NFC normalisation, ZWJ/ZWNJ handling
  charset.py   recognizer classes (CTC blank + Devanagari + Latin + symbols), coverage report
  metrics.py   Levenshtein, CER, WER, matched CER, order-free word F1, corpus (micro-averaged) scores
  layout.py    put OCR boxes in reading order
scripts/
  make_synthetic_lines.py  render Hindi text lines (Wikipedia or your text file) as image + .txt pairs
  peek_indicpixel.py    download one IndicPixel shard, save image + .txt pairs, report
  baseline_paddleocr.py run PaddleOCR on a labelled folder, write results.csv + summary.json
  init_labels.py        create empty .txt label files for new photos
  build_test_set.py     build the real-photo test set (rotate, crop, strip EXIF, write labels)
notebooks/
  phase0_baseline_kaggle.ipynb   the whole of Phase 0 on Kaggle
data/test_photos/       real test photos + labels (not committed), labelling rules
tests/                  pytest suite
```

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                       # 32 tests, no GPU needed

# 1. Our own synthetic Hindi lines (needs Pillow with Raqm; fonts download into fonts/)
python scripts/make_synthetic_lines.py --source wikipedia --n 300 --out data/synth_hindi_lines

# 2. Baseline on those lines
python scripts/baseline_paddleocr.py --images data/synth_hindi_lines \
    --lang hi --ocr-version PP-OCRv5 --out-dir outputs/baseline_synth_own

# 3. Baseline on the real photos (see data/test_photos/README.md for how the set is built)
python scripts/baseline_paddleocr.py --images data/test_photos \
    --lang hi --ocr-version PP-OCRv5 --out-dir outputs/baseline_real
```

PaddleOCR 3.x supports Hindi (`lang="hi"`) with PP-OCRv5 and PP-OCRv3, not PP-OCRv6, so the baseline pins PP-OCRv5.

For street photos the headline number is the **matched CER**: every labelled line is compared with the stretch of output words that matches it best (one-to-one), and output text that matches no labelled line (small print, background posters) is ignored. Plain CER counts that extra text as errors: on the real-photo baseline plain CER is 61.3% while matched CER is 19.2%. An order-free word F1 (`bag_f1`) is reported too; its precision shows how much extra text was read.

Phone photos are shrunk to a 1280 px long side for text detection only (`--det-max-side`); at full 12 MP resolution PP-OCRv5 detection runs a Kaggle CPU session out of memory. The recognizer still reads full-resolution crops.

The baseline runs with oneDNN off: PaddlePaddle 3.3 has a CPU bug where every prediction fails with `ConvertPirAttribute2RuntimeAttribute not support`. Crashed images are reported separately and never counted as CER, and the script exits with an error if every image fails.

## Data and licences

| Resource | Use | Licence |
| --- | --- | --- |
| [Hindi Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) (`20231101.hi`) | Text for our synthetic lines | CC BY-SA 3.0 |
| Noto Sans / Serif Devanagari | Fonts for synthetic lines | SIL Open Font License |
| [IndicPixel / BhartiOCR](https://huggingface.co/datasets/Faizaniqbal/BhartiOCR) | 13.25M synthetic samples, 23 Indic languages | Gated; GitHub says Apache 2.0, the HF card says "other": read the terms before training |
| [IndicOCR](https://huggingface.co/bodhan-ai/indic-ocr) | Benchmark | Indic Open Model License v1.0 |
| [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) | Phase 0 baseline, pretrained detector | Apache 2.0 |
| DataCluster Labs sample photos (Hindi Text, Indian Signboard) | Private real-photo **test** set only: not redistributed, not used for training | Sample licence (some samples CC BY-NC-ND 4.0) |

IndicPixel has no English, so Latin-script training lines will come from synthetic generation in Phase 1.

**Privacy rule:** no real customer or office documents (KYC, cheques, passbooks) anywhere in this repo, in training or in tests.

## Licence

Code: Apache 2.0 (add the LICENSE file from GitHub's licence picker when you create the repo).
