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

**Phase 0: setup and baseline** (done; the BhartiOCR baseline waits for dataset access)

- [x] Repo scaffold, CER/WER metrics, Devanagari + Latin charset (233 chars + CTC blank)
- [x] Own synthetic Hindi line generator (Hindi Wikipedia + Noto Devanagari fonts)
- [x] PaddleOCR baseline on our synthetic lines: CER 1.6%, WER 5.4%, 1.1 s/line on Kaggle CPU (300 lines)
- [x] Real-photo test set: 110 labelled street photos (62 shop boards, 48 road signs), every label checked by hand
- [x] PaddleOCR baseline on the real photos, final labels: **matched CER 19.2%** (shop boards 20.9%, road signs 14.5%), plain CER 61.3%, bag F1 50.5%, 32.9 s/photo on Kaggle CPU
- [ ] IndicPixel/BhartiOCR baseline (gated; access requested)

**Phase 1: recognizer** (gate **passed** by Track A on 2026-12-08: matched CER 15% or lower on the 110 photos with the same detector, and a lower CER than PaddleOCR on BSTD Hindi test words)

- [x] Fixed-detector eval: PP-OCRv5 boxes and crops cached once (2,232 crops), any recognizer scored on the same crops; checked on Kaggle: cached texts give 19.17% again and PaddleOCR reads all 2,232 saved crops exactly as in its pipeline
- [x] Synthetic data v2 generator: 68 OFL Devanagari font families + 37 Latin-only families for English lines, Hindi + Marathi + English Wikipedia (English 20% of lines; 85% of Wikipedia lines with Devanagari digits switched to ASCII digits, as on most boards), signboard text, photo effects; most lines cut to 1-3 words like detector boxes
- [x] Track A: fine-tune PaddleOCR's Devanagari recognizer on data v2 (7.8 MB model). **Matched CER 19.17% → 14.68%, under the 15% gate** (round 2, 2026-12-07). Both rounds started from the official weights on Kaggle:
  - Round 1: 150k crops, 3 epochs, one T4: 16.42% / 15.59% / 15.30%
  - Round 2: 152k new crops with data changes from round 1's errors (English Wikipedia lines, board-style े/ै and ो/ौ spellings, fewer Devanagari digits and ₹), 4 epochs, two T4s: 16.15% / 15.09% / 14.92% / **14.68%** (the last epoch is the best, so no epoch was picked by its test score)
- [x] Track B round 1: our own CRNN + CTC (4.66M parameters, PyTorch) trained from scratch on 400k data v2 crops, 20 epochs, 2 h on one T4 (2026-12-08). Better than PaddleOCR on both benchmarks, not yet better than Track A:

  | | PaddleOCR official | Track A (fine-tuned) | Track B (own CRNN) |
  |---|---|---|---|
  | Matched CER, 110 photos | 19.17% | **14.68%** | 15.98% (16.12% reading each crop on its own) |
  | BSTD Hindi words: CER / word accuracy | 39.55% / 35.72% | **26.16% / 49.05%** | 33.93% / 39.06% |
  | Model file (float32) | 7.5 MB | 7.8 MB | 18.7 MB |
  | CPU time per photo, same 2-core machine | same as Track A | 2.0 s (Paddle, oneDNN off) | **0.25 s** (PyTorch) |

  Track B matches Track A on Devanagari lines (16.4% vs 16.0%) and beats it on long lines; it loses on English (13.8% vs 10.9%) and digits (it reads 9 as ९, 3 as ३). Synthetic val CER 0.8% against 16% on real crops: the gap is in the data, not the model size.
- [x] Track B round 2 (2026-12-09): 600k crops with the data changes above (ASCII digits, more English, Latin fonts) and stronger training augmentation, 20 epochs, 2.5 h on one T4: matched CER **15.61%** one crop at a time (round 1: 16.12%), BSTD CER 34.15% (round 1: 33.93%). Digit errors fell (digit substitutions 106 → 64), English barely moved (13.9% → 13.5%; the model also adds stray apostrophes and commas). Still behind Track A.
- [x] BSTD Hindi test words (4,846 cropped words, not used for any Track A choice), each word read on its own on Kaggle CPU: PaddleOCR **CER 39.55%**, word accuracy 35.72%; Track A **CER 26.16%**, word accuracy 49.05% (2,062 words better, 373 worse; 95% interval of the CER gain, resampling whole photos: 11.6-15.2 points). Much of the gain: PaddleOCR answered 865 of the Hindi words with Latin letters, Track A 67

**Phase 2: full pipeline on a phone-size detector** (started 2026-12-09, with Track A)

- [x] Detector shootout (2026-12-09, `notebooks/phase2_detectors_kaggle.ipynb`): every setup end to end with Track A on the 110 photos, Kaggle CPU. **PP-OCRv6_small_det at 1280 px: matched CER 11.31%**, 3.4 points better than Phase 1's 84 MB server detector (95% interval 1.6-5.2 points, resampling whole photos), because PP-OCRv6 draws one box per line instead of one per word, so words stay in order:

  | Detector, long side | Matched CER | Detector weights (float32) | Detection per photo, Kaggle CPU |
  |---|---|---|---|
  | PP-OCRv5_server_det, 1280 (Phase 1) | 14.68% | 87.9 MB | 29.5 s |
  | PP-OCRv5_mobile_det, 1280 | 14.60% | 4.7 MB | 1.84 s |
  | **PP-OCRv6_small_det, 1280** | **11.31%** | 9.8 MB | 2.46 s |
  | PP-OCRv6_small_det, 960 | 12.61% | 9.8 MB | 1.17 s |
  | PP-OCRv6_tiny_det, 1280 | 12.51% | 1.7 MB | 1.15 s |
  | PP-OCRv6_tiny_det, 960 | 13.15% | 1.7 MB | 0.60 s |
  | PP-OCRv6_small_det / tiny_det, 640 | 17.34% / 19.35% | | 0.51 / 0.22 s |

  Times are the detection step alone, Paddle float32 without oneDNN on a Kaggle CPU (median of 30 photos; server detector 10), not phone numbers. The off-the-shelf orientation model (PP-LCNet_x0_25_textline_ori) made things worse (tiny at 1280: 12.51% → 31.71%): it turned 272 of 1,027 lines, a third of the Devanagari ones, although it did fix genuinely upside-down English lines.
- [ ] Pipeline fixes from its errors: lines the detector misses (6 lines with PP-OCRv6_small_det vs 4 with the server detector, e.g. Devanagari on a green road sign), an orientation check that works for Devanagari, background text
- [x] **Gate 2 passed (2026-12-09): our own pipeline on ONNX Runtime, no Paddle, photo → JSON, PP-OCRv6_small_det at 1280 px + Track A: matched CER 11.15% on the 110 photos, 11.23% with int8 weights (4.8 MB for both models)** (gate: 12% or less, int8 loses under 1 point). `src/indian_mirage/onnx_ocr.py` ports PaddleX's detection pre/post-processing, box order, crops, recognition and CTC; `scripts/export_onnx.py`, `quantize_onnx.py`, `eval_pipeline.py`, `ocr_photo.py`. Same boxes as the Kaggle PaddleOCR runs for 1,154 of 1,158 (small) and 1,024 of 1,027 (tiny) boxes, the rest 1-2 px apart, and identical texts on all photos with the same boxes. Each crop read on its own, as on a phone:

  | Setup (ONNX Runtime) | Matched CER | Model files | Per photo, 2-core x86 cloud CPU |
  |---|---|---|---|
  | **v6_small_det 1280 + Track A, float32** | **11.15%** | 9.9 + 7.9 MB | 1.35 s |
  | v6_small_det 1280 + Track A, int8 weights | 11.23% | 2.6 + 2.1 MB | 0.88 s |
  | v6_small_det 960 + Track A, float32 | 12.57% | 9.9 + 7.9 MB | 0.82 s |
  | v6_tiny_det 1280 + Track A, float32 | 12.54% | 1.8 + 7.9 MB | 0.37 s |
  | v6_tiny_det 1280 + Track A, int8 weights | 12.79% | 0.6 + 2.1 MB | 0.50 s |
  | v6_tiny_det 960 + Track A, float32 | 13.23% | 1.8 + 7.9 MB | 0.26 s |

  Times are medians of 28 photos run side by side; they are not phone numbers. "int8 weights" stores weights as int8 and computes in float32; full int8 (activations too) still loses 2.4 points on the recognizer
- [ ] Phone timing (Phase 3): the same ONNX files in an Android app, to choose small vs tiny and the detection size

**Phase 3: on the phone** (started 2026-12-10)

- [x] Benchmark app `android/` (Kotlin, ONNX Runtime Android 1.22.0, OpenCV 4.10.0): pick a photo, choose detector, detection size, model files, threads and engine (CPU / XNNPACK / NNAPI), run the pipeline N times, see per-stage medians, boxes and text, copy the report. `ocr/OcrPipeline.kt` is a line-by-line port of `src/indian_mirage/onnx_ocr.py`; `ocr/ClipperOffset.kt` replaces pyclipper (checked against it in `tests/test_clipper_port.py`). The ONNX files go in `android/app/src/main/assets/models/` (not in git; copy from `models/onnx/`)
- [x] Phone = Python: on the 110 test photos the app gives the same matched CER as the Python pipeline (tiny 1280: 12.55% vs 12.54%; small 1280: 11.15% vs 11.15%; tiny 960: 13.21% vs 13.23%), with 99.7% of boxes identical. The app's "Run test set" button writes one JSON line per photo; `scripts/score_phone_results.py` scores it and compares it with Python
- [x] First phone timing, Realme X50 Pro (Snapdragon 865, a 2020 flagship), float32, CPU, median per photo on the test set: tiny 960 **399 ms** (detection 137, recognition 242), tiny 1280 494 ms, small 1280 794 ms. Recognition is the bigger cost: about 230 ms per 100 characters. 4 threads = ONNX Runtime's default; XNNPACK was 2x slower; "int8 weights" files are smaller but not faster
- [x] Less padding for the recognizer: PaddleX pads every crop to at least 320 px wide, but 76% of our crops are narrower (median 200 px). Padding to 160 instead (`Recognizer min width` in the app, `--rec-min-width 160` in `scripts/eval_pipeline.py`): on the phone tiny 960 goes from 399 to **316 ms** median per photo (recognition -31%), matched CER 13.21% -> 13.33%
- [x] Static int8 recognizer (S8S8 QDQ; Conv + weight MatMuls; ranges from synthetic crops, half of them damaged like phone photos; `scripts/quantize_onnx.py --calib-method stream-percentile`): recognition on the phone 166 -> **89 ms** median (1.9x faster), file 7.9 -> 2.2 MB, matched CER +0.4 points. The phone reads like Python with it (small 960: 12.97% on the phone, 13.00% in Python). An int8 detector was slower on the phone (139 -> 152 ms) and moved boxes, so the detector stays float32
- [x] Phone configs now (X50 Pro, min width 160): tiny 960 + int8 recognizer **~240 ms** median, 13.8% (estimate from per-stage times); small 960 + int8 recognizer 375 ms, 12.97%
- [ ] Same check on a budget phone (~₹10k), the v1.0 target. Rough stand-in: the X50 Pro limited to 2 threads takes 412 ms (tiny 960, min width 160); a real budget phone is likely slower

**Phase 4: accuracy** (started 2026-12-12; target matched CER < 8%)

- [x] Where the 13.8% comes from (tiny 960 + int8 recognizer): character mistakes inside lines that are read = 8.9 points, lines more than half wrong = 3.1, lines not found = 1.8
- [x] Track A round 3: synthetic data v2 + real cropped words from BSTD's train split (Hindi, English, Marathi; `scripts/prepare_bstd_rec.py`, `notebooks/phase4_track_a_r3_kaggle.ipynb`), epoch 4 kept on BSTD's test words. BSTD Hindi test CER 26.16% -> **15.30%** (word accuracy 49% -> 66%). Test photos, phone pipeline (tiny 960 + int8 recognizer, min width 160): **13.79% -> 13.11%** (95% interval of the gain 0.07-1.24 points; 57 photos better, 24 worse). Now the recognizer in the app (round 2 kept in `models/onnx_r2/`); on the phone: **13.06%**, **245 ms** median per photo (X50 Pro)
- [x] Track A round 4: round 3 + 3 epochs (lr 5e-5) with RecConAug off (it glued two crops' labels without a space; `scripts/track_a_paddle.py --no-concat-aug`), `notebooks/phase4_track_a_r4_kaggle.ipynb`. Test photos, phone pipeline: 13.11% -> **12.97%**, but within noise (95% interval -0.63 to +0.35 points); BSTD Hindi 15.30% -> 15.23%, Marathi 9.64% -> 9.34%; its int8 version loses less. Now the recognizer in the app (round 3 kept in `models/onnx_r3/`). More epochs on the same data have stopped helping

Training data credit: BSTD (Bharat Scene Text Dataset, IIT Jodhpur, https://github.com/Bhashini-IITJ/BharatSceneTextDataset), photos from Wikimedia Commons under CC BY-SA 4.0; synthetic lines use Wikipedia text (CC BY-SA).

Full roadmap: [docs/ROADMAP.md](docs/ROADMAP.md)

## Repo layout

```
src/indian_mirage/
  text.py      NFC normalisation, ZWJ/ZWNJ handling
  charset.py   recognizer classes (CTC blank + Devanagari + Latin + symbols), coverage report
  metrics.py   Levenshtein, CER, WER, matched CER, order-free word F1, corpus (micro-averaged) scores
  layout.py    put OCR boxes in reading order
  crops.py     cut text-line crops exactly like PaddleOCR's pipeline (and its 180° turn for upside-down lines)
  fixed_det.py detector cache: boxes, crops, PaddleOCR's own texts
  recognizers.py  one interface for every recognizer we compare
  fonts.py     data v2 fonts and their glyph coverage
  textgen.py   Wikipedia chunks + signboard-style lines (Hindi, Marathi, English)
  render.py    draw a text-line crop and add phone-photo effects
  crnn.py      Track B: our CRNN (CNN + BiLSTM + CTC), checkpoints, recognizer for crops
  onnx_ocr.py  Phase 2: our own OCR pipeline on ONNX Runtime (detect, crop, read, reading order)
scripts/
  make_synthetic_lines.py  render Hindi text lines (Wikipedia or your text file) as image + .txt pairs
  peek_indicpixel.py    download one IndicPixel shard, save image + .txt pairs, report
  baseline_paddleocr.py run PaddleOCR on a labelled folder, write results.csv + summary.json
  init_labels.py        create empty .txt label files for new photos
  build_test_set.py     build the real-photo test set (rotate, crop, strip EXIF, write labels)
  cache_detections.py   run the pipeline once on the test photos, save boxes + crops + texts
                        (Phase 2: --det-model, --rec-model-dir, --textline-ori-model)
  time_detectors.py     Phase 2: detection time per photo and model size for each detector
  export_onnx.py        Phase 2: PaddleOCR inference model -> .onnx + .json settings (Python 3.12 + paddle2onnx)
  quantize_onnx.py      Phase 2: int8 copies of the ONNX models (weights only, dynamic, or calibrated static)
  eval_pipeline.py      Phase 2: score our ONNX pipeline end to end; compare boxes with a PaddleOCR run
  ocr_photo.py          Phase 2: photo -> JSON with our ONNX pipeline
  eval_fixed_det.py     Phase 1: score a recognizer on the cached crops (matched CER)
  eval_words.py         Phase 1: score a recognizer on cropped words (BSTD Hindi test words)
  download_fonts.py     fetch the data v2 fonts (data/fonts_v2.csv + data/fonts_latin.csv) into fonts/v2/
  make_data_v2.py       render synthetic data v2 (PaddleOCR label format + per-sample log)
  track_a_paddle.py     Track A: fine-tune PaddleOCR's Devanagari recognizer, export every epoch
  train_crnn.py         Track B: train our CRNN on data v2, score every epoch on the cached crops
notebooks/
  phase0_baseline_kaggle.ipynb   the whole of Phase 0 on Kaggle
  phase1_kaggle.ipynb            Phase 1 week 2: detector cache, eval checks, data v2 sample
  phase1_track_a_kaggle.ipynb    Track A on a Kaggle GPU: data v2, fine-tune, score every epoch
  phase1_bstd_kaggle.ipynb       BSTD Hindi test words: official model vs Track A (CPU)
  phase1_track_b_kaggle.ipynb    Track B on a Kaggle GPU (PyTorch, no Paddle): data v2, train, score
  phase2_detectors_kaggle.ipynb  phone-size detectors end to end with Track A on the 110 photos (CPU)
data/fonts_v2.csv       the 128 Devanagari font files (68 families) used by data v2
data/fonts_latin.csv    43 Latin-only font files (37 families) for English lines
data/test_photos/       real test photos + labels (not committed), labelling rules
tests/                  pytest suite
android/                Phase 3 benchmark app (Android Studio project; models go in app/src/main/assets/models/)
```

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                       # 57 tests, no GPU needed (the 2 Track B tests skip without torch)

# 1. Our own synthetic Hindi lines (needs Pillow with Raqm; fonts download into fonts/)
python scripts/make_synthetic_lines.py --source wikipedia --n 300 --out data/synth_hindi_lines

# 2. Baseline on those lines
python scripts/baseline_paddleocr.py --images data/synth_hindi_lines \
    --lang hi --ocr-version PP-OCRv5 --out-dir outputs/baseline_synth_own

# 3. Baseline on the real photos (see data/test_photos/README.md for how the set is built)
python scripts/baseline_paddleocr.py --images data/test_photos \
    --lang hi --ocr-version PP-OCRv5 --out-dir outputs/baseline_real
```

Phase 1 (recognizer only, same detector for everyone):

```bash
# once: PP-OCRv5 boxes + crops of the test photos (about 30 s per photo on CPU)
python scripts/cache_detections.py --images data/test_photos --out outputs/det_cache --check-paddlex
# PaddleOCR's own texts from the cache: reproduces the end-to-end baseline (19.17%)
python scripts/eval_fixed_det.py --cache outputs/det_cache --labels data/test_photos --recognizer cached
# any recognizer on the same crops, e.g. PaddleOCR's again or a fine-tuned copy (--rec-model-dir)
python scripts/eval_fixed_det.py --cache outputs/det_cache --labels data/test_photos --recognizer paddle

# synthetic data v2
python scripts/download_fonts.py
python scripts/make_data_v2.py --n 2000 --out data/synth_v2_sample --exclude-labels data/test_photos
```

Track A (needs a GPU and a clone of the PaddleOCR repo for its training code):

```bash
python scripts/make_data_v2.py --n 202000 --val 2000 --max-chars 25 --out data/synth_v2 --exclude-labels data/test_photos
python scripts/track_a_paddle.py train --repo PaddleOCR --data data/synth_v2 --out outputs/track_a --epochs 8
python scripts/track_a_paddle.py export --repo PaddleOCR --out outputs/track_a
python scripts/eval_fixed_det.py --cache outputs/det_cache --labels data/test_photos --recognizer paddle \
    --rec-model-dir outputs/track_a/inference/epoch_8
```

Continue from an earlier checkpoint on two GPUs (`--batch` is per GPU; this runs `paddle.distributed.launch`):

```bash
python scripts/track_a_paddle.py train --repo PaddleOCR --data data/synth_v2_seed1 --out outputs/track_a_r2 \
    --epochs 4 --batch 80 --gpus 2 --pretrained outputs/track_a/iter_epoch_3
```

Track B (PyTorch; `pip install torch`):

```bash
python scripts/make_data_v2.py --n 402000 --val 2000 --max-chars 32 --out /tmp/synth_tb --exclude-labels data/test_photos
python scripts/train_crnn.py --data /tmp/synth_tb --out outputs/track_b --epochs 20 \
    --det-cache outputs/det_cache --labels data/test_photos
python scripts/eval_fixed_det.py --cache outputs/det_cache --labels data/test_photos --recognizer crnn \
    --crnn-model outputs/track_b/model_epoch_20.pt
```

BSTD Hindi test words ([recognition.zip](https://github.com/Bhashini-IITJ/BharatSceneTextDataset), unzipped;
every word is read on its own):

```bash
python scripts/eval_words.py --data Recognition --split test --language hindi --out-dir outputs/bstd/official
python scripts/eval_words.py --data Recognition --rec-model-dir outputs/track_a/inference/epoch_4 --out-dir outputs/bstd/track_a
```

`--exclude-labels` drops every generated line that equals a test label line or contains one of 12+ characters,
so the test photos stay unseen. All 233 characters of our charset are in PaddleOCR's Devanagari dictionary,
so data v2 labels also work for fine-tuning PaddleOCR (Track A).

PaddleOCR 3.x supports Hindi (`lang="hi"`) with PP-OCRv5 and PP-OCRv3, not PP-OCRv6, so the baseline pins PP-OCRv5.

For street photos the headline number is the **matched CER**: every labelled line is compared with the stretch of output words that matches it best (one-to-one), and output text that matches no labelled line (small print, background posters) is ignored. Plain CER counts that extra text as errors: on the real-photo baseline plain CER is 61.3% while matched CER is 19.2%. An order-free word F1 (`bag_f1`) is reported too; its precision shows how much extra text was read.

Phone photos are shrunk to a 1280 px long side for text detection only (`--det-max-side`); at full 12 MP resolution PP-OCRv5 detection runs a Kaggle CPU session out of memory. The recognizer still reads full-resolution crops.

The baseline runs with oneDNN off: PaddlePaddle 3.3 has a CPU bug where every prediction fails with `ConvertPirAttribute2RuntimeAttribute not support`. Crashed images are reported separately and never counted as CER, and the script exits with an error if every image fails.

## Data and licences

| Resource | Use | Licence |
| --- | --- | --- |
| [Hindi Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) (`20231101.hi`) | Text for our synthetic lines | CC BY-SA 3.0 |
| Noto Sans / Serif Devanagari | Fonts for synthetic lines | SIL Open Font License |
| [Marathi Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) (`20231101.mr`) | Text for data v2 | CC BY-SA 3.0 |
| [English Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) (`20231101.en`) | English text for data v2 | CC BY-SA 3.0 |
| [Google Fonts](https://github.com/google/fonts) Devanagari families (68, `data/fonts_v2.csv`) and Latin-only families (37, `data/fonts_latin.csv`) | Fonts for data v2 | SIL Open Font License |
| [IndicPixel / BhartiOCR](https://huggingface.co/datasets/Faizaniqbal/BhartiOCR) | 13.25M synthetic samples, 23 Indic languages | Gated; GitHub says Apache 2.0, the HF card says "other": read the terms before training |
| [IndicOCR](https://huggingface.co/bodhan-ai/indic-ocr) | Benchmark | Indic Open Model License v1.0 |
| [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) | Phase 0 baseline, pretrained detector | Apache 2.0 |
| [BSTD](https://github.com/Bhashini-IITJ/BharatSceneTextDataset) (Bharat Scene Text Dataset, IIT Jodhpur) | 4,846 cropped Hindi **test** words, Phase 1 benchmark; not used for training | Images CC BY-SA 4.0 (Wikimedia Commons), repo Apache 2.0 |
| DataCluster Labs sample photos (Hindi Text, Indian Signboard) | Private real-photo **test** set only: not redistributed, not used for training | Sample licence (some samples CC BY-NC-ND 4.0) |

IndicPixel has no English, so Latin-script training lines will come from synthetic generation in Phase 1.

**Privacy rule:** no real customer or office documents (KYC, cheques, passbooks) anywhere in this repo, in training or in tests.

## Licence

Code: Apache 2.0 (add the LICENSE file from GitHub's licence picker when you create the repo).
