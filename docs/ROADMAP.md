# Roadmap

Living version with diagrams and the learning plan: [Indian Mirage roadmap doc](https://claude.ai/artifact/4NUTEGZgPCVsrTEq9Ax17L)

MVP = Phase 0 to 4, about 12 weeks at a part-time pace. The next phase starts only when the previous gate passes.

| Phase | Weeks | Work | Deliverable | Gate |
| --- | --- | --- | --- | --- |
| 0. Setup and baseline | 1 | Kaggle GPU, repo, IndicPixel Hindi subset, 100 real photos, PaddleOCR baseline | Baseline report (CER per language) | |
| 1. Devanagari + English recognizer | 2 to 5 | CRNN + CTC on synthetic lines, then mix in real lines; error analysis on matras and conjuncts | Recognizer v1 + eval notebook | Hindi CER < 8% on real test lines |
| 2. Full pipeline | 6 to 7 | Fine-tune a pretrained tiny DBNet detector, line crop and deskew, photo to text to JSON | CLI demo + Hugging Face Space | Works end to end on the 100 test photos |
| 3. Tiny and on the phone | 8 to 10 | int8 quantization, ONNX/TFLite export, Kotlin + CameraX app, fully offline | APK demo | < 15 MB, < 200 ms on a budget phone |
| 4. Benchmark and publish | 11 to 12 | Side-by-side with IndicOCR edge on the same test set and phone; model card, release, blog | v1.0 public release | Benchmark published |
| 5. More scripts | 2 to 3 per script | Bengali-Assamese, Tamil, Telugu, Gujarati, then the rest; Perso-Arabic last | One release per script | |
| 6. Forms and extraction | ~4 | KYC, cheque, passbook fields to structured JSON, synthetic forms only | Indian Mirage Forms demo | |
