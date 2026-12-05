# Real test photos: collection and labelling rules

This folder holds the **real-world test set**. It is the number that matters:
a model can score 95% on synthetic lines and much lower on a phone photo.
Photos and labels stay on your machine (see `.gitignore`); only this README is committed.

## Current set (v0, December 2026)

110 street photos from the free sample sets of **DataCluster Labs**
("Hindi Text Data" and "Indian Signboard", phone photos taken in India in 2020–2021):

| Prefix | Count | What |
| --- | --- | --- |
| `shop_` | 62 | shop boards, clinic boards, posters, menus, notices (Hindi, some Marathi, some English) |
| `sign_` | 48 | road and direction signs (Hindi + English, mostly Delhi NCR) |

Credit: photos by DataCluster Labs (datacluster.ai). **Use them only as a private test set**:
do not commit them, do not upload them publicly, do not train on them. Some DataCluster
samples are licensed CC BY-NC-ND 4.0 with "no training of commercial models", so this
is the safe reading.

What was left out of the 300 downloaded photos: duplicates, near-duplicates, Tamil
signboards (kept aside for the Tamil phase), Punjabi, photos too blurred or too far
to read, a private person's visiting card, a residence sign with a house address, and
local election posters with candidates' photos. Number plates, a bystander, a bank
account number and photographer watermarks were cropped out. EXIF (including GPS)
is stripped from every file.

### Files

```
shop_001.jpg  shop_001.txt      # image + ground truth
...
manifest.csv                    # name, source file, rotation, crop, size, note to check
labels_draft.jsonl              # the draft labels the set was built from
skipped.csv                     # source photos that were left out and why
```

The images are resized so the long side is at most 2560 px.

### Rebuild

```bash
python scripts/build_test_set.py \
    --src-root "C:/Users/<you>/Downloads/hindi_text_sample_100" \
    --labels data/test_photos/labels_draft.jsonl --out data/test_photos
```

Existing `.txt` files are never overwritten (your corrections are safe) unless you pass `--force`.

## Checking the draft labels

The labels were drafted by reading each photo, **not** with an OCR engine, so the
benchmark is not biased towards any model.

* 2026-12-05: the 27 photos whose note said check, guess or blurry were checked at
  zoom against the original photos; 20 labels were corrected. Those rows have a date
  in the `checked` column of `manifest.csv`. The three blurry readings were then
  confirmed by Himanshu: shop_001 जुता, shop_021 सौंवली, shop_051 खरारी.
* Later the same day the other 83 photos were checked the same way; 28 labels were
  corrected (mostly separate sign panels split into their own lines, and spellings
  exactly as printed, such as नौएडा, रोड़, ऊँचाई). Five blurry readings were then
  confirmed by Himanshu: shop_042 गेट, shop_047 वैल्डिंग (as painted), sign_026 हुडा,
  sign_030 पौघे (as painted), sign_043 Northcap.

To check a photo: open `manifest.csv` in Excel (it is saved as UTF-8 with a BOM, so
Hindi shows correctly), open the `.jpg` and its `.txt` side by side, and fix the `.txt`.
If a photo is hopeless, delete both files and its line in the manifest.

## How to write a label

1. Type **exactly** what is printed: same spelling, same matras, same numbers,
   even if the sign has a spelling mistake. Devanagari digits stay Devanagari (`१५`).
2. One visual line of text per line in the `.txt`, top to bottom, left to right.
3. Keep English as English and Hindi/Marathi in Devanagari. Do not transliterate.
4. Text on separate panels or columns goes on separate lines, even if it sits at the
   same height.
5. Skip text you cannot read yourself (too small or blurred), text cut off by the
   photo edge in the middle of a line, and scripts other than Devanagari and Latin
   (Urdu, Gurmukhi, Tamil). Words partly hidden by leaves are written in full only
   if you can still read them with confidence.
6. Camera watermarks and timestamps printed on the photo ("2021.03.05 20:16") are
   real text in the image, so they are labelled.
7. Use a Hindi keyboard (Google Indic Keyboard / Gboard Hindi) so matras go in
   the right Unicode order. Save as UTF-8.

The scoring script normalises Unicode (NFC), drops ZWJ/ZWNJ and collapses spaces,
so you do not need to worry about invisible characters or double spaces.

## How it is scored

* **CER / WER**: lines are compared in reading order.
* **Bag F1** (order-free): words are matched as a set, ignoring order. On a street
  photo, two boards side by side can be read in either order and both are right,
  so bag F1 is the fairer number for scene text. It also shows when a model reads
  text we skipped (lower precision).

## Adding your own photos later

Shoot them like a normal user would: phone camera, some tilt, some shadow,
not perfectly flat. Name them `<type>_<number>.jpg` (for example `news_001.jpg`,
`menu_003.jpg`) with a same-name `.txt`; `python scripts/init_labels.py data/test_photos`
creates empty `.txt` files for new images.

**Never photograph:** KYC documents, cheques, passbooks, ID cards, anything with
a real person's name, account number or address, or anything from the office.
