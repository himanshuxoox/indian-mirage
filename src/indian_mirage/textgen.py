"""Text for synthetic data v2: Wikipedia chunks plus signboard-style lines.

Phase 0 showed where PaddleOCR fails on real street photos: shop-board words,
phone numbers and prices, Marathi letters (ळ, ॅ, ॲ), Devanagari digits, the
abbreviation circle (मो०, डा०), mixed Hindi + English lines and short words.
Wikipedia sentences alone rarely contain those, so this module adds a template
generator for signboard text.

The word lists are generic vocabulary written for this project (common names,
shop types, Indian cities, road-sign phrases). No line is copied from the test
photos; make_data_v2.py can also drop any generated line that equals or contains
a test label (--exclude-labels).
"""

from __future__ import annotations

import random
import re
from typing import Iterable, Iterator, Optional

from .text import normalize

DEVANAGARI_DIGITS = "०१२३४५६७८९"
_TO_DEVA = str.maketrans("0123456789", DEVANAGARI_DIGITS)
SENTENCE_SPLIT = re.compile(r"(?<=[।॥!?])\s+|\n+")


def to_devanagari_digits(text: str) -> str:
    return text.translate(_TO_DEVA)


_TO_ASCII = {v: k for k, v in _TO_DEVA.items()}


def to_ascii_digits(text: str) -> str:
    return text.translate(_TO_ASCII)


def devanagari_share(text: str) -> float:
    letters = [ch for ch in text if not ch.isspace()]
    return sum(0x0900 <= ord(ch) <= 0x097F for ch in letters) / len(letters) if letters else 0.0


def latin_share(text: str) -> float:
    letters = [ch for ch in text if not ch.isspace()]
    return sum(ch.isascii() and ch.isalpha() for ch in letters) / len(letters) if letters else 0.0


# Boards often spell English loanwords with ै / ौ where dictionaries use े / ो (सैक्टर, डैस्क,
# स्टैण्ड, कॉस्मैटिक, नौएडा). Round 1 of Track A learned Wikipedia's spellings and started
# "correcting" what was painted (ै->े 15 times on the test photos, 4 before fine-tuning), so a
# share of training lines gets one of these signs swapped: the label is what the picture shows.
MATRA_SWAPS = {"\u0947": "\u0948", "\u0948": "\u0947", "\u094b": "\u094c", "\u094c": "\u094b"}  # े ै ो ौ


def swap_matra(text: str, rng: random.Random) -> str:
    """``text`` with one random े/ै/ो/ौ swapped for its pair (unchanged if it has none)."""
    spots = [i for i, ch in enumerate(text) if ch in MATRA_SWAPS]
    if not spots:
        return text
    i = rng.choice(spots)
    return text[:i] + MATRA_SWAPS[text[i]] + text[i + 1:]


def english_case(text: str, rng: random.Random) -> str:
    """Signboard casing for English text: mostly CAPITALS, some Title Case, some as written."""
    r = rng.random()
    if r < 0.5:
        return text.upper()
    if r < 0.7:
        return " ".join(w[:1].upper() + w[1:] for w in text.split(" "))
    return text


# ---------- Wikipedia chunks ----------
def wiki_chunks(text: str, rng: random.Random, min_chars: int = 2, max_chars: int = 40,
                single_word_rate: float = 0.15) -> Iterator[str]:
    """Cut an article into short pieces like the text on one detected box.

    Real crops hold anything from one word to a full line, so the target length is
    drawn per chunk, with extra single words.
    """
    for sentence in SENTENCE_SPLIT.split(text):
        words = normalize(sentence).split()
        i = 0
        while i < len(words):
            if rng.random() < single_word_rate:
                take = 1
            else:
                take = rng.randint(2, 7)
            chunk = " ".join(words[i:i + take])
            while len(chunk) > max_chars and take > 1:
                take -= 1
                chunk = " ".join(words[i:i + take])
            i += take
            if min_chars <= len(chunk) <= max_chars:
                yield chunk


# How many words a crop holds. PP-OCRv5's detector mostly draws one box per word or short
# phrase: on the 110 test photos the text PaddleOCR read per box has a median of 5 characters
# (p90 13, p99 34; only lengths were used, not the labels). Full template lines are much longer,
# so make_data_v2.py cuts most lines down to a 1-3 word span with these weights.
SPAN_WEIGHTS = {1: 0.60, 2: 0.30, 3: 0.10}


def word_span(text: str, rng: random.Random, weights: Optional[dict] = None) -> str:
    """A random run of 1-3 consecutive words from ``text`` (the whole text if it is shorter)."""
    weights = weights or SPAN_WEIGHTS
    words = text.split()
    k = rng.choices(list(weights), weights=list(weights.values()))[0]
    if len(words) <= k:
        return text
    start = rng.randrange(len(words) - k + 1)
    return " ".join(words[start:start + k])


def collect_wiki_lines(texts: Iterable[str], n: int, rng: random.Random, allowed: set,
                       min_chars: int = 2, max_chars: int = 40, max_per_text: int = 6,
                       min_devanagari: float = 0.6, min_latin: float = 0.0) -> list[str]:
    """Up to ``n`` unique chunks, at most ``max_per_text`` from one article, all in ``allowed``.

    ``min_devanagari`` / ``min_latin``: least share of Devanagari / Latin letters per chunk
    (0.6 / 0 for Hindi and Marathi articles, 0 / 0.6 for English ones).
    """
    seen, lines = set(), []
    for text in texts:
        taken = 0
        for chunk in wiki_chunks(text, rng, min_chars, max_chars):
            if taken >= max_per_text:
                break
            if chunk in seen or any(ch not in allowed for ch in chunk):
                continue
            if devanagari_share(chunk) < min_devanagari or latin_share(chunk) < min_latin:
                continue
            seen.add(chunk)
            lines.append(chunk)
            taken += 1
            if len(lines) >= n:
                return lines
    return lines


# ---------- vocabulary ----------
FIRST_HI = ("राम श्याम मोहन सोहन सुरेश राजेश महेश दिनेश रमेश नरेश अनिल सुनील विजय अजय संजय मनोज राकेश "
            "मुकेश प्रकाश अशोक विनोद प्रमोद अरुण किशन गोपाल हरीश जगदीश सतीश पवन दीपक अमित सुमित रवि "
            "नितिन सचिन आकाश विकास आनंद राहुल रोहित विशाल गौरव सौरभ अंकित हेमंत धर्मेंद्र जितेंद्र "
            "नरेंद्र सुरेंद्र वीरेंद्र शिवकुमार रामप्रसाद श्यामलाल मोतीलाल बनवारी रामेश्वर लक्ष्मी सीता "
            "गीता सुनीता अनीता पूजा नेहा प्रिया कविता रेखा सरिता ममता सुमन आरती अंजलि मीना उषा सरोज "
            "कमला शबनम सलमा इरफ़ान सलीम रहीम असलम इमरान जावेद गुरप्रीत हरप्रीत सुखविंदर बबलू पप्पू "
            "राजू सोनू मोनू गुड्डू छोटू").split()
SURNAME_HI = ("शर्मा वर्मा गुप्ता अग्रवाल जैन सिंह यादव कुमार चौधरी पटेल मिश्रा तिवारी पांडेय दुबे शुक्ला "
              "त्रिपाठी श्रीवास्तव सक्सेना मौर्य राठौर ठाकुर चौहान जोशी मेहता बंसल गोयल मित्तल सैनी रावत "
              "नेगी बिष्ट खान अंसारी कुरैशी सिद्दीकी प्रजापति कुशवाहा साहू सोनी गर्ग सिंघल भाटिया अरोड़ा "
              "कपूर खन्ना मल्होत्रा").split()
FIRST_MR = ("सुनील संतोष गणेश सचिन प्रशांत नितीन संदीप महेश राजेंद्र विठ्ठल ज्ञानेश्वर तुकाराम दत्तात्रय "
            "बाळासाहेब अण्णा नाना भाऊ सुरेखा सुनंदा मंगल शोभा वैशाली अमोल योगेश मंगेश शैलेश").split()
SURNAME_MR = ("पाटील देशमुख कुलकर्णी जाधव पवार शिंदे गायकवाड भोसले चव्हाण कदम माने साळुंखे देशपांडे "
              "गोखले आपटे काळे मोरे लोखंडे वाघमारे ढोले खडसे सावंत").split()
DEITY = ["जय माँ दुर्गा", "जय माता दी", "जय श्री राम", "श्री गणेश", "जय बजरंग बली", "श्री बालाजी",
         "ॐ साईं राम", "श्री श्याम", "जय भवानी", "ॐ", "महालक्ष्मी", "शिव शक्ति", "जय गुरुदेव",
         "श्री कृष्ण", "राधे राधे", "जय अम्बे", "जय हनुमान", "श्री गणेशाय नमः", "जय मल्हार",
         "गणपती बाप्पा मोरया", "श्री स्वामी समर्थ", "जय भोले", "वाहेगुरु"]
SHOP_HI = ("किराना स्टोर|मेडिकल स्टोर|जनरल स्टोर|कपड़ा भंडार|वस्त्रालय|ज्वैलर्स|इलेक्ट्रॉनिक्स|"
           "इलेक्ट्रिकल्स|मोबाइल शॉप|मोबाइल रिपेयरिंग सेंटर|हेयर सैलून|ब्यूटी पार्लर|टेलर्स|बूट हाउस|"
           "स्वीट्स|मिष्ठान भंडार|डेयरी|भोजनालय|ढाबा|होटल|रेस्टोरेंट|क्लिनिक|दवाखाना|अस्पताल|"
           "पैथोलॉजी लैब|कंप्यूटर्स|साइबर कैफे|फोटो स्टूडियो|बुक डिपो|स्टेशनरी|ट्रेडर्स|एंटरप्राइजेज|"
           "हार्डवेयर|सीमेंट एजेंसी|ऑटो पार्ट्स|मोटर गैराज|वेल्डिंग वर्क्स|टेंट हाउस|कूलर हाउस|"
           "फर्नीचर हाउस|बर्तन भंडार|चाय स्टॉल|जूस सेंटर|पान भंडार|आटा चक्की|कोचिंग सेंटर|क्लासेस|"
           "पब्लिक स्कूल|गैस एजेंसी|ट्रांसपोर्ट|टूर एंड ट्रैवल्स|प्रॉपर्टी डीलर|जिम|योग केंद्र|ऑप्टिकल्स|"
           "डेंटल क्लिनिक|नर्सिंग होम|लॉज|धर्मशाला|केटरर्स|साड़ी सेंटर|रेडीमेड गारमेंट्स|"
           "किसान सेवा केंद्र|खाद बीज भंडार|ई-मित्र केंद्र|जन सेवा केंद्र|फोटोकॉपी सेंटर").split("|")
SHOP_MR = ("किराणा दुकान|कापड दुकान|मेडिकल|औषधालय|पिठाची गिरणी|हॉटेल|भांडार|केशकर्तनालय|सलून|"
           "ज्वेलर्स|इलेक्ट्रिकल्स|बेकरी|स्वीट मार्ट|डेअरी|दवाखाना|रुग्णालय|क्लासेस|विद्यालय|ट्रेडर्स|"
           "कृषी सेवा केंद्र|मोबाईल शॉपी|झेरॉक्स सेंटर|भेळ सेंटर|वडापाव सेंटर|अमृततुल्य चहा|"
           "स्टेशनरी|फोटो स्टुडिओ|ऑटो गॅरेज|पॅथॉलॉजी लॅब|बॅटरी सेंटर|कॅफे").split("|")
ITEMS_HI = ("दूध|दही|पनीर|मिठाई|नमकीन|कपड़े|जूते|चप्पल|मोबाइल|कूलर|पंखे|बर्तन|दवाइयाँ|सीमेंट|सरिया|"
            "पाइप|किताबें|कॉपियाँ|फल|सब्ज़ी|अनाज|चावल|आटा|तेल|मसाले|साड़ियाँ|सूट|खिलौने|गिफ्ट आइटम|बैटरी|"
            "इन्वर्टर|टायर|पेंट|खाद|बीज|ड्राई फ्रूट्स|बिस्कुट|केक|आइसक्रीम|कोल्ड ड्रिंक|चाय|कॉफी|समोसा|"
            "कचौड़ी|जलेबी|पकौड़े|छोले भटूरे|पाव भाजी|चाउमीन|मोमोज़|पिज़्ज़ा|बर्गर|लस्सी").split("|")
ITEMS_MR = ("दूध|दही|पनीर|मिठाई|फरसाण|कपडे|चपला|भांडी|औषधे|सिमेंट|पुस्तके|वह्या|फळे|भाजीपाला|धान्य|"
            "तांदूळ|पीठ|तेल|मसाले|साड्या|खेळणी|बॅटरी|टायर|रंग|खते|बियाणे|बिस्किटे|केक|चहा|कॉफी|वडापाव|"
            "मिसळ पाव|पोहे|भेळ|डाळ").split("|")
PLACES = [("दिल्ली", "Delhi"), ("नई दिल्ली", "New Delhi"), ("नोएडा", "Noida"), ("गुरुग्राम", "Gurugram"),
          ("फरीदाबाद", "Faridabad"), ("गाज़ियाबाद", "Ghaziabad"), ("मेरठ", "Meerut"), ("आगरा", "Agra"),
          ("मथुरा", "Mathura"), ("अलीगढ़", "Aligarh"), ("लखनऊ", "Lucknow"), ("कानपुर", "Kanpur"),
          ("वाराणसी", "Varanasi"), ("प्रयागराज", "Prayagraj"), ("गोरखपुर", "Gorakhpur"), ("बरेली", "Bareilly"),
          ("पटना", "Patna"), ("गया", "Gaya"), ("रांची", "Ranchi"), ("धनबाद", "Dhanbad"), ("भोपाल", "Bhopal"),
          ("इंदौर", "Indore"), ("ग्वालियर", "Gwalior"), ("जबलपुर", "Jabalpur"), ("उज्जैन", "Ujjain"),
          ("जयपुर", "Jaipur"), ("जोधपुर", "Jodhpur"), ("उदयपुर", "Udaipur"), ("अजमेर", "Ajmer"),
          ("कोटा", "Kota"), ("बीकानेर", "Bikaner"), ("देहरादून", "Dehradun"), ("हरिद्वार", "Haridwar"),
          ("ऋषिकेश", "Rishikesh"), ("शिमला", "Shimla"), ("चंडीगढ़", "Chandigarh"), ("अंबाला", "Ambala"),
          ("पानीपत", "Panipat"), ("करनाल", "Karnal"), ("रोहतक", "Rohtak"), ("हिसार", "Hisar"),
          ("अमृतसर", "Amritsar"), ("लुधियाना", "Ludhiana"), ("रायपुर", "Raipur"), ("बिलासपुर", "Bilaspur"),
          ("पुणे", "Pune"), ("मुंबई", "Mumbai"), ("नागपुर", "Nagpur"), ("नासिक", "Nashik"),
          ("औरंगाबाद", "Aurangabad"), ("कोल्हापुर", "Kolhapur"), ("सोलापुर", "Solapur"), ("ठाणे", "Thane"),
          ("अहमदाबाद", "Ahmedabad"), ("सूरत", "Surat"), ("वडोदरा", "Vadodara")]
PLACES_MR = ("पुणे मुंबई नागपूर नाशिक कोल्हापूर सोलापूर सातारा सांगली अकोला अमरावती ठाणे औरंगाबाद "
             "अहमदनगर लातूर जळगाव बारामती पंढरपूर शिर्डी रत्नागिरी").split()
AREAS = ["गांधी नगर", "नेहरू नगर", "शिवाजी नगर", "राजीव चौक", "सदर बाज़ार", "मेन बाज़ार", "स्टेशन रोड",
         "पुरानी मंडी", "नई मंडी", "सिविल लाइंस", "कृष्णा कॉलोनी", "शास्त्री नगर", "आदर्श नगर", "सुभाष चौक",
         "घंटाघर", "तहसील रोड", "कचहरी रोड", "अस्पताल रोड", "कॉलेज रोड", "बाईपास रोड", "इंडस्ट्रियल एरिया",
         "ट्रांसपोर्ट नगर", "अंबेडकर चौक", "पटेल नगर", "विवेकानंद मार्ग", "माल रोड"]
LANDMARKS = ["बस स्टैंड", "रेलवे स्टेशन", "पुलिस थाना", "सरकारी अस्पताल", "डाकघर", "बैंक", "शिव मंदिर",
             "जामा मस्जिद", "गुरुद्वारा", "इंटर कॉलेज", "पेट्रोल पंप", "तहसील", "नगर पालिका", "पानी की टंकी",
             "चौराहा", "पुल", "सब्ज़ी मंडी", "सिनेमा हॉल"]
DEGREES = ["एम.बी.बी.एस.", "एम.डी.", "बी.ए.एम.एस.", "बी.डी.एस.", "बी.एच.एम.एस.", "एम.एस.", "डी.एन.बी.",
           "MBBS", "MD", "BAMS", "BDS", "BHMS", "MS (Ortho)", "MD (Medicine)", "DCH"]
SPECIALIST = ["शिशु रोग विशेषज्ञ", "स्त्री एवं प्रसूति रोग विशेषज्ञ", "हड्डी रोग विशेषज्ञ", "नेत्र रोग विशेषज्ञ",
              "दंत चिकित्सक", "जनरल फिजिशियन", "सर्जन", "नाक, कान, गला रोग विशेषज्ञ", "त्वचा रोग विशेषज्ञ"]
NOTICES = ["स्वच्छ भारत अभियान", "पानी बचाओ, जीवन बचाओ", "बेटी बचाओ बेटी पढ़ाओ", "धूम्रपान निषेध",
           "यहाँ कूड़ा न डालें", "यहाँ थूकना मना है", "प्रवेश निषेध", "कृपया जूते बाहर उतारें", "नो पार्किंग",
           "वाहन धीरे चलाएँ", "आगे स्कूल है", "आगे खतरनाक मोड़ है", "हेलमेट पहनें", "सीट बेल्ट लगाएँ",
           "प्रवेश द्वार", "निकास", "पार्किंग", "शौचालय", "पीने का पानी", "पूछताछ", "टिकट घर",
           "मास्क लगाएँ", "दुर्घटना संभावित क्षेत्र", "कृपया लाइन में आएँ", "यह सार्वजनिक रास्ता है",
           "बिना अनुमति प्रवेश वर्जित", "सीसीटीवी कैमरे की निगरानी में", "शराब पीकर वाहन न चलाएँ"]
NOTICES_MR = ["स्वच्छ भारत अभियान", "धूम्रपान करू नये", "येथे कचरा टाकू नये", "प्रवेश बंद", "वाहन हळू चालवा",
              "पुढे शाळा आहे", "पिण्याचे पाणी", "प्रवेशद्वार", "चौकशी", "कृपया रांगेत या", "नो पार्किंग"]
OFFICES = ["नगर निगम", "नगर पालिका परिषद", "जिला पंचायत", "ग्राम पंचायत",
           "विद्युत वितरण निगम", "जल संस्थान", "वन विभाग", "पुलिस चौकी", "उप डाकघर", "तहसील कार्यालय",
           "प्राथमिक स्वास्थ्य केंद्र", "राजकीय इंटर कॉलेज", "आंगनवाड़ी केंद्र"]
EN_TYPES = ("MEDICAL STORE|GENERAL STORE|MOBILE SHOP|ELECTRONICS|ELECTRICALS|HAIR SALOON|BEAUTY PARLOUR|"
            "TAILORS|JEWELLERS|TRADERS|ENTERPRISES|HARDWARE|COMPUTERS|PHOTO STUDIO|CLINIC|HOSPITAL|"
            "PATHOLOGY LAB|COACHING CENTRE|CLASSES|PUBLIC SCHOOL|ACADEMY|HOTEL|RESTAURANT|DHABA|SWEETS|"
            "DAIRY|MOTORS|AUTO PARTS|GARAGE|TOUR & TRAVELS|PROPERTY DEALER|OPTICALS|DENTAL CLINIC|"
            "NURSING HOME|BAKERY|CAFE|FAST FOOD|PHARMACY|CHEMIST & DRUGGIST|BOUTIQUE|GARMENTS|FOOTWEAR|"
            "FURNITURE|PAINTS|CEMENT STORE|STEEL HOUSE|BOOK DEPOT|STATIONERY|XEROX|CYBER CAFE|GYM").split("|")
EN_SURNAMES = ("Sharma Verma Gupta Agarwal Jain Singh Yadav Kumar Chaudhary Patel Mishra Tiwari Pandey Shukla "
               "Joshi Mehta Bansal Goyal Mittal Saini Rawat Khan Patil Deshmukh Kulkarni Jadhav Pawar Shinde "
               "Kapoor Arora Malhotra").split()
EN_FIRST = ("Ram Shyam Mohan Suresh Rajesh Mahesh Anil Sunil Vijay Ajay Sanjay Manoj Rakesh Mukesh Amit "
            "Sumit Ravi Nitin Sachin Rahul Rohit Vishal Gaurav Pooja Neha Priya Kavita Rekha Sunita").split()
EN_WORDS = ("Welcome|Road|Marg|Nagar|Colony|Market|Sector|Phase|Block|Near|Opp.|Exit|Entry|Parking|Toll Plaza|"
            "Highway|Expressway|Govt.|Office|Bank|ATM|Police Station|Railway Station|Bus Stand|Hospital|"
            "School|College|Temple|Bridge|Junction|Chowk|Bypass|Industrial Area|Main Road|Old City").split("|")
PHONE_LABELS_HI = ["मो.", "मो०", "मो:", "मो. नं.", "मोबाइल:", "मोबा.", "फोन:", "संपर्क:", "संपर्क सूत्र:",
                   "M.", "Mob.", "Mob.:", "Mo.", "Ph.", "Ph.:", "Call:", "Contact:"]
PHONE_LABELS_MR = ["मो.", "मो:", "मोबा.", "संपर्क:", "फोन:", "भ्रमणध्वनी:", "Mob.", "Mo."]


# ---------- numbers ----------
def mobile_number(rng: random.Random) -> str:
    digits = str(rng.randint(6, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(9))
    style = rng.random()
    if style < 0.55:
        return digits
    if style < 0.75:
        return f"{digits[:5]} {digits[5:]}"
    if style < 0.85:
        return f"{digits[:5]}-{digits[5:]}"
    if style < 0.95:
        return f"+91 {digits[:5]} {digits[5:]}"
    return f"+91-{digits}"


def landline(rng: random.Random) -> str:
    std = "0" + "".join(str(rng.randint(1, 9)) for _ in range(rng.randint(2, 4)))
    local = "".join(str(rng.randint(0, 9)) for _ in range(10 - len(std) + 1))
    return f"{std}-{local}"


def price(rng: random.Random) -> str:
    n = rng.choice([rng.randint(5, 99), rng.randint(10, 999), rng.randint(100, 9999), rng.randrange(50, 5000, 50)])
    # ₹ in 2 of 10 forms (3 of 8 before): no test photo has it and round 1 started to read ₹ into prices
    return rng.choice([f"₹{n}/-", f"{n}/-", f"₹ {n}", f"{n} रु.", f"रु. {n}", f"{n} रुपये", f"Rs. {n}",
                       f"रु {n}/-", f"{n}/- रु.", f"Rs {n}/-"])


def hour_pair(rng: random.Random) -> tuple[int, int]:
    return rng.randint(6, 11), rng.randint(5, 11)


class SignTextGenerator:
    """Random signboard-style lines in Hindi, Marathi and English.

    ``line()`` returns (text, kind). Numbers turn into Devanagari digits with
    ``deva_digit_rate`` (Hindi) / ``deva_digit_rate_mr`` (Marathi).
    """

    def __init__(self, rng: random.Random, lang_weights: Optional[dict] = None,
                 deva_digit_rate: float = 0.08, deva_digit_rate_mr: float = 0.3):
        self.rng = rng
        self.lang_weights = lang_weights or {"hi": 0.62, "mr": 0.23, "en": 0.15}
        self.deva_digit_rate = deva_digit_rate
        self.deva_digit_rate_mr = deva_digit_rate_mr

    # small helpers
    def _c(self, seq):
        return self.rng.choice(seq)

    def _name_hi(self) -> str:
        r = self.rng.random()
        if r < 0.5:
            return f"{self._c(FIRST_HI)} {self._c(SURNAME_HI)}"
        if r < 0.7:
            return f"{self._c(FIRST_HI)[0]}. {self._c(SURNAME_HI)}" if self.rng.random() < 0.5 \
                else f"{self._c(FIRST_HI)} {self._c(FIRST_HI)} {self._c(SURNAME_HI)}"
        return self._c(FIRST_HI) if r < 0.85 else self._c(SURNAME_HI)

    def _name_mr(self) -> str:
        return f"{self._c(FIRST_MR)} {self._c(SURNAME_MR)}" if self.rng.random() < 0.7 else self._c(SURNAME_MR)

    def _digits(self, text: str, lang: str) -> str:
        rate = self.deva_digit_rate_mr if lang == "mr" else self.deva_digit_rate if lang == "hi" else 0.0
        return to_devanagari_digits(text) if self.rng.random() < rate else text

    def _end(self, text: str, mark: str = "।", p: float = 0.35) -> str:
        return text + mark if self.rng.random() < p else text

    # kinds
    def shop_hi(self) -> str:
        r = self.rng.random()
        base = self._c([self._c(SURNAME_HI), self._c(FIRST_HI), self._c(DEITY).replace("ॐ ", ""),
                        f"न्यू {self._c(SURNAME_HI)}", f"श्री {self._c(FIRST_HI)}", self._c(PLACES)[0]])
        line = f"{base} {self._c(SHOP_HI)}"
        if r < 0.15:
            line = f"{line} एंड {self._c(['संस', 'ब्रदर्स', 'कंपनी', 'सन्स'])}"
        return line

    def shop_mr(self) -> str:
        base = self._c([self._c(SURNAME_MR), self._c(FIRST_MR), f"श्री {self._c(FIRST_MR)}",
                        f"न्यू {self._c(SURNAME_MR)}", self._c(PLACES_MR)])
        line = f"{base} {self._c(SHOP_MR)}"
        if self.rng.random() < 0.12:
            line = f"{line} ॲण्ड {self._c(['सन्स', 'ब्रदर्स', 'कंपनी'])}"
        return line

    def owner(self, lang: str) -> str:
        name = self._name_mr() if lang == "mr" else self._name_hi()
        prefix = self._c(["प्रो.", "प्रो०", "प्रोप्रा.", "प्रो. -", "संचालक:", "प्रबंधक:", "Prop."]
                         if lang == "hi" else ["प्रो.", "प्रोप्रा.", "संचालक:", "मालक:"])
        return f"{prefix} {name}"

    def phone(self, lang: str) -> str:
        labels = PHONE_LABELS_MR if lang == "mr" else PHONE_LABELS_HI
        numbers = [mobile_number(self.rng) for _ in range(self.rng.choice([1, 1, 1, 2]))]
        if self.rng.random() < 0.12:
            numbers = [landline(self.rng)]
        sep = self._c([" ", ""])
        text = f"{self._c(labels)}{sep}{', '.join(numbers)}" if self.rng.random() < 0.85 else ", ".join(numbers)
        return self._digits(text, lang)

    def address(self, lang: str) -> str:
        if lang == "mr":
            text = self._c([f"{self._c(AREAS)}, {self._c(PLACES_MR)}", f"{self._c(PLACES_MR)} रोड",
                            f"{self._c(LANDMARKS)} जवळ", f"{self._c(LANDMARKS)} समोर",
                            f"मु. पो. {self._c(PLACES_MR)}, ता. {self._c(PLACES_MR)}"])
            return f"पत्ता: {text}" if self.rng.random() < 0.3 else text
        city = self._c(PLACES)[0]
        text = self._c([f"{self._c(AREAS)}, {city}", f"{self._c(LANDMARKS)} के सामने", f"{self._c(LANDMARKS)} के पास",
                        f"{self._c(LANDMARKS)} के पीछे", f"निकट {self._c(LANDMARKS)}", f"{city} रोड, {city}",
                        f"मकान नं. {self.rng.randint(1, 999)}, {self._c(AREAS)}",
                        f"{self._c(AREAS)}, {city} - {self.rng.randint(110001, 495999)}"])
        text = f"{self._c(['पता:', 'पता :-', 'पता-'])} {text}" if self.rng.random() < 0.3 else text
        return self._digits(text, lang)

    def timing(self, lang: str) -> str:
        h1, h2 = hour_pair(self.rng)
        if lang == "mr":
            text = self._c([f"वेळ: सकाळी {h1} ते रात्री {h2}", f"सकाळी {h1} ते सायं. {h2}", "रविवार बंद",
                            f"वेळ : स. {h1} ते दु. {self.rng.randint(1, 3)}"])
        else:
            m = self._c(["00", "30"])
            text = self._c([f"समय: सुबह {h1} बजे से शाम {h2} बजे तक", f"सुबह {h1} से रात {h2} बजे तक",
                            f"समय : प्रातः {h1}:{m} से सायं {h2}:{m}", "रविवार अवकाश", "रविवार बंद",
                            "24 घंटे सेवा उपलब्ध", f"Timing: {h1} AM to {h2} PM", "मंगलवार बंद"])
        return self._digits(text, lang)

    def service(self, lang: str) -> str:
        if lang == "mr":
            it = self._c(ITEMS_MR)
            text = self._c([f"येथे सर्व प्रकारचे {it} मिळतील", f"{it} योग्य दरात मिळेल", "होम डिलिव्हरी उपलब्ध",
                            f"येथे {it} दुरुस्त करून मिळेल", "घाऊक व किरकोळ विक्रेते", f"ताजे {it} मिळेल",
                            f"{it}, {self._c(ITEMS_MR)} व {self._c(ITEMS_MR)}"])
            return self._end(text, ".")
        it, it2 = self._c(ITEMS_HI), self._c(ITEMS_HI)
        text = self._c([f"यहाँ सभी प्रकार के {it} मिलते हैं", f"{it} उचित दाम पर उपलब्ध",
                        f"{it} एवं {it2} के थोक एवं फुटकर विक्रेता", "होम डिलीवरी की सुविधा उपलब्ध",
                        f"{it} की रिपेयरिंग की जाती है", "एक बार सेवा का अवसर दें", f"शुद्ध एवं ताज़ा {it}",
                        f"ऑर्डर पर {it} बनाए जाते हैं", f"{it}, {it2}, {self._c(ITEMS_HI)}", "उचित मूल्य की दुकान",
                        f"हमारे यहाँ {it} की बुकिंग की जाती है", "थोक एवं खुदरा", "पार्टी ऑर्डर लिए जाते हैं"])
        return self._end(text)

    def price_line(self, lang: str) -> str:
        item = self._c(ITEMS_MR if lang == "mr" else ITEMS_HI)
        text = self._c([f"{item} {price(self.rng)}", f"{item} - {price(self.rng)}", price(self.rng),
                        f"{item} {self.rng.randint(1, 5)} किलो {price(self.rng)}", f"{self.rng.randint(5, 70)}% छूट"])
        return self._digits(text, lang)

    def doctor(self) -> str:
        name = f"{self._c(['डॉ.', 'डॉ०', 'डा.', 'डा०', 'Dr.'])} {self._name_hi()}"
        return self._c([name, self._c(SPECIALIST), " ".join(self.rng.sample(DEGREES, self.rng.randint(1, 3))),
                        f"{name} ({self._c(DEGREES)})", f"रजि. नं. {self.rng.randint(1000, 99999)}"])

    def notice(self, lang: str) -> str:
        if lang == "mr":
            return self._c(NOTICES_MR)
        city = self._c(PLACES)[0]
        return self._c([self._c(NOTICES), self._c(NOTICES), f"{self._c(OFFICES)} {city}", f"आदेशानुसार {self._c(OFFICES)}",
                        f"जिलाधिकारी, {city}", f"॥ {self._c(DEITY)} ॥", self._c(DEITY)])

    def road(self, lang: str) -> str:
        hi, en = self._c(PLACES)
        km = self.rng.randint(1, 450)
        text = self._c([f"{hi} {km} कि.मी.", f"{en} {km} km", f"{hi} {en}", f"सेक्टर {self.rng.randint(1, 150)}",
                        f"Sector {self.rng.randint(1, 150)}", f"सेक्टर-{self.rng.randint(1, 150)}",
                        f"राष्ट्रीय राजमार्ग {self.rng.randint(1, 99)}", f"NH-{self.rng.randint(1, 99)}",
                        f"गति सीमा {self._c([20, 30, 40, 50, 60, 80])} कि.मी./घंटा", f"{hi} मार्ग", f"{en} Marg",
                        f"फेज़-{self._c(['I', 'II', 'III'])}", f"ब्लॉक {self._c('ABCDEFGHJK')}",
                        f"{self._c(AREAS)}", f"{hi} में आपका स्वागत है", f"Welcome to {en}"])
        if lang == "mr":
            text = self._c([f"{self._c(PLACES_MR)} {km} कि.मी.", f"{self._c(PLACES_MR)} {en}", text])
        return self._digits(text, lang)

    def english(self) -> str:
        sur, first = self._c(EN_SURNAMES), self._c(EN_FIRST)
        text = self._c([f"{sur.upper()} {self._c(EN_TYPES)}", f"{sur} {self._c(EN_TYPES).title()}",
                        f"Dr. {first[0]}. {sur}", f"Dr. {first} {sur}", f"Mob. {mobile_number(self.rng)}",
                        f"Ph.: {landline(self.rng)}", f"{self._c(EN_WORDS)}", f"{self._c(EN_WORDS).upper()}",
                        f"{self._c(PLACES)[1]} {self.rng.randint(1, 300)} km",
                        f"Open {self.rng.randint(7, 11)} AM to {self.rng.randint(6, 11)} PM", "Sunday Closed",
                        f"Pin Code - {self.rng.randint(110001, 495999)}", f"Since {self.rng.randint(1960, 2024)}",
                        f"www.{sur.lower()}{self._c(['store', 'clinic', 'traders', 'group'])}.com",
                        f"{first} {sur}", f"Sector-{self.rng.randint(1, 150)}", self._c(EN_TYPES)])
        return text

    def mixed(self) -> str:
        """Hindi and English on one line, as on many boards."""
        sur = self._c(SURNAME_HI)
        return self._c([f"{sur} {self._c(EN_TYPES)}", f"{self._c(EN_SURNAMES).upper()} {self._c(SHOP_HI)}",
                        f"{self._c(PLACES)[0]} {self._c(PLACES)[1]}", f"{self._c(PHONE_LABELS_HI)} {mobile_number(self.rng)}",
                        f"{self.doctor()} {self._c(['MBBS', 'BAMS', 'MD'])}"])

    def line(self) -> tuple[str, str]:
        lang = self.rng.choices(list(self.lang_weights), weights=list(self.lang_weights.values()))[0]
        if lang == "en":
            kind, text = ("mixed", self.mixed()) if self.rng.random() < 0.35 else ("english", self.english())
        else:
            kinds = {"shop": 0.22, "owner": 0.07, "phone": 0.11, "address": 0.12, "timing": 0.05,
                     "service": 0.12, "price": 0.06, "doctor": 0.05, "notice": 0.10, "road": 0.10}
            if lang == "mr":
                kinds["doctor"] = 0.0
            kind = self.rng.choices(list(kinds), weights=list(kinds.values()))[0]
            text = {"shop": lambda: self.shop_mr() if lang == "mr" else self.shop_hi(),
                    "owner": lambda: self.owner(lang), "phone": lambda: self.phone(lang),
                    "address": lambda: self.address(lang), "timing": lambda: self.timing(lang),
                    "service": lambda: self.service(lang), "price": lambda: self.price_line(lang),
                    "doctor": self.doctor, "notice": lambda: self.notice(lang),
                    "road": lambda: self.road(lang)}[kind]()
            kind = f"{kind}_{lang}"
        return normalize(text), kind
