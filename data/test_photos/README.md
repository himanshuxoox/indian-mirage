# Real test photos: collection and labelling rules

This folder holds the **real-world test set**. It is the number that matters:
a model can score 95% on synthetic lines and much lower on a phone photo.
Photos stay on your machine (see `.gitignore`); only this README is committed.

## What to collect: 100 photos

| Type | Count | Examples |
| --- | --- | --- |
| Newspaper / printed page | 25 | Hindi newspaper column, magazine, book page |
| Signboards | 25 | shop boards, road signs, railway/metro signs |
| Menus, notices, posters | 25 | restaurant menu, society notice, pamphlet |
| Mixed Hindi + English | 25 | bills, product labels, bilingual boards |

Shoot them like a normal user would: phone camera, some tilt, some shadow,
not perfectly flat. Variety beats perfection.

**Never photograph:** KYC documents, cheques, passbooks, ID cards, anything with
a real person's name, account number or address, or anything from the office.

## File naming

`<type>_<number>.jpg` + a same-name `.txt`:

```
news_001.jpg   news_001.txt
sign_014.jpg   sign_014.txt
menu_003.jpg   menu_003.txt
mixed_020.jpg  mixed_020.txt
```

Run `python scripts/init_labels.py data/test_photos` to create the empty `.txt` files.

## How to write a label

1. Type **exactly** what is printed: same spelling, same matras, same numbers,
   even if the sign has a spelling mistake.
2. One visual line of text per line in the `.txt`, top to bottom, left to right.
3. Keep English as English and Hindi in Devanagari. Do not transliterate.
4. Skip text you cannot read yourself (too small or blurred). If the whole photo
   is unreadable, delete it and take another.
5. Use a Hindi keyboard (Google Indic Keyboard / Gboard Hindi) so matras go in
   the right Unicode order. Save as UTF-8.

The scoring script normalises Unicode (NFC), drops ZWJ/ZWNJ and collapses spaces,
so you do not need to worry about invisible characters or double spaces.
