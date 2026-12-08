"""Decide from an ad's text whether it is an Algerian creative, and what it sells.

Only the written part of the ad is used (page name, title, body, link text). The rules are
precision-first: an ad is accepted as Algerian only when the text shows it (dinar prices,
"58 ولاية", an Algerian phone number, a wilaya name ...). Ads that merely *run* in Algeria
but show no such evidence stay ``unknown`` and are left out unless the user opts in.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from ai_engine.text_processing.chars import ARABIC_LETTER, clean_characters

Origin = Literal["algerian", "foreign", "unknown"]

_ARABIC = re.compile(f"[{ARABIC_LETTER}]")
_FOREIGN_SCRIPT = re.compile("[Ѐ-ӿऀ-ॿ฀-๿぀-ヿ一-鿿가-힯]")
_DIGIT_SEPARATORS = re.compile(r"(?<=\d)[ .\-](?=\d)")

_WILAYA_COUNT = re.compile(r"(\d{2})\s*(?:ولاي[ةه]|wilayas?\b)")
_OFFICIAL_WILAYA_COUNTS = {48, 58, 68, 69}
_DINAR = re.compile(r"\d\s*(?:دج|د\.ج|دينار|دنانير|da\b|dzd\b|dinars?\b)|(?:دج|dzd)\b")
_PHONE_INTERNATIONAL = re.compile(r"(?:\+|\b00)213[567]\d{8}\b")
_PHONE_LOCAL = re.compile(r"(?<!\d)0[567]\d{8}(?!\d)")
_FOREIGN_PHONE = re.compile(r"(?:\+|\b00)(?!213)(?:212|216|218|20|966|971|974|965|962|964|90|33|44|1)\d{7,}")

_COUNTRY = re.compile(r"الجزا[ئي]ر|دزاير|\balg[ée]rie\b|\balgeria\b|\bdz\b|\ben alg[ée]rie\b")
_NATIONWIDE = re.compile(
    r"(?:كل|جميع|كامل|لكل|لجميع|لكامل)\s*(?:ال)?ولايات|التراب الوطني|ربوع الوطن|"
    r"toutes? les wilayas?|partout en alg[ée]rie|territoire national"
)
_DELIVERY = re.compile(r"توصيل|نوصل|يوصل|توصل|livraison|livr[ée]|delivery|الدفع عند الاستلام|paiement à la livraison")

_WILAYAS = ["وهران", "قسنطينة", "سطيف", "عنابة", "البليدة", "تلمسان", "بجاية", "باتنة", "بسكرة", "ورقلة", "غرداية", "الشلف", "بومرداس", "تيبازة", "المدية", "مستغانم", "سكيكدة", "جيجل", "بشار", "أدرار", "ادرار", "تمنراست", "الجلفة", "المسيلة", "غليزان", "معسكر", "تيارت", "سعيدة", "خنشلة", "تبسة", "قالمة", "الطارف", "ميلة", "البويرة", "الأغواط", "الاغواط", "النعامة", "تيسمسيلت", "تندوف", "إليزي", "اليزي", "تيميمون", "تقرت", "المنيعة", "جانت"] + [
    "تيزي وزو", "برج بوعريريج", "سيدي بلعباس", "عين الدفلى", "سوق أهراس", "سوق اهراس", "أم البواقي",
    "ام البواقي", "عين تموشنت", "الوادي", "البيض", "باب الزوار", "الحراش", "بئر خادم", "الدار البيضاء",
    "أولاد جلال", "عين صالح", "بني عباس", "برج باجي مختار", "عين قزام",
]  # fmt: skip
_WILAYAS_LATIN = ["alger", "oran", "setif", "sétif", "annaba", "blida", "tlemcen", "bejaia", "béjaïa", "batna", "biskra", "ouargla", "ghardaia", "ghardaïa", "chlef", "boumerdes", "boumerdès", "tipaza", "medea", "médéa", "mostaganem", "skikda", "jijel", "bechar", "béchar", "adrar", "tamanrasset", "djelfa", "msila", "relizane", "mascara", "tiaret", "saida", "saïda", "khenchela", "tebessa", "tébessa", "guelma", "mila", "bouira", "laghouat", "tindof", "illizi", "kouba", "hydra", "cheraga", "chéraga", "birkhadem", "rouiba"] + ["tizi ouzou", "bordj bou arreridj", "sidi bel abbes", "ain defla", "souk ahras", "el oued", "bab ezzouar"]
# "الدار البيضاء" is also Casablanca and "الوادي"/"البيض" are common words: they only count
# next to other evidence, so they are listed as weak.
_WEAK_WILAYAS = {"الدار البيضاء", "الوادي", "البيض", "mascara", "mila", "hydra", "alger"}

_COURIERS = re.compile(
    r"yalidine|ياليدين|zr ?express|maystro|noest|ecotrack|procolis|guepex|بريد الجزائر|"
    r"alg[ée]rie poste|\bccp\b|baridi ?mob|بريدي ?موب|ouedkniss|واد ?كنيس|\bdjezzy\b|\bmobilis\b|ooredoo alg"
)
_DARJA = ["بزاف", "واش", "راهو", "راهي", "راهم", "تاع", "نتاع", "تاعنا", "كاين", "كاينة", "برك", "دوك", "خاوتي", "يعطيكم", "ديرو", "حوسو", "تحوس", "نحوس", "ماتراطيش", "ماتفوتوش", "بلاصة", "باطل", "شحال", "قداش", "وشنو", "دراهم", "صوارد", "bzaf", "kayen", "khouya", "khawti", "chhal"]

_FOREIGN_CURRENCY = re.compile(
    r"\d\s*(?:ريال|درهم|جنيه|ليرة|د\.إ|د\.م|ر\.س|ج\.م|د\.ت|sar\b|mad\b|dhs?\b|egp\b|aed\b|tnd\b|usd\b|eur\b|[€$£])|"
    r"[€$£]\s*\d|دينار (?:تونسي|ليبي|كويتي|أردني|عراقي|بحريني)"
)
_FOREIGN_COUNTRY = re.compile(
    r"المغرب|تونس|السعودية|المملكة|مصر|الإمارات|الامارات|ليبيا|الأردن|العراق|الكويت|قطر|عمان|تركيا|"
    r"\bmaroc\b|\btunisie\b|\bmorocco\b|\begypt\b|\bsaudi\b|\buae\b|\bdubai\b|\bturkey\b|\bturkiye\b"
)
DEFAULT_BLOCKED_PAGES = ["temu", "shein", "aliexpress", "alibaba", "amazon", "trendyol", "noon", "netflix", "spotify", "binance", "bybit", "1xbet", "melbet", "linebet", "betwinner", "duolingo", "tiktok", "capcut", "canva", "shopify", "coursera", "udemy", "booking.com", "airbnb"]

CATEGORIES: dict[str, tuple[str, ...]] = {
    "beauty": (
        "كريم", "سيروم", "بشرة", "البشرة", "شعر", "الشعر", "عطر", "عطور", "مكياج", "تجميل", "شامبو", "صابون",
        "تبييض", "تساقط", "parfum", "maquillage", "crème", "creme", "sérum", "serum", "cosmétique", "shampoing",
    ),
    "fashion": (
        "فستان", "حذاء", "أحذية", "ملابس", "عباية", "حجاب", "قميص", "سروال", "جاكيت", "معطف", "حقيبة", "ساعة",
        "نظارات", "بيجامة", "طقم", "صباط", "سبادري", "robe", "chaussure", "basket", "sac", "montre", "veste",
        "pyjama", "ensemble", "lunettes",
    ),
    "electronics": (
        "هاتف", "سماعات", "سماعة", "شاحن", "بطارية", "لابتوب", "حاسوب", "كاميرا", "تلفاز", "بلوتوث", "smartphone",
        "téléphone", "telephone", "écouteurs", "ecouteurs", "chargeur", "laptop", "pc", "caméra", "camera", "tv",
        "bluetooth", "power bank", "airpods",
    ),
    "home": (
        "مطبخ", "خلاط", "مكنسة", "طنجرة", "مقلاة", "أثاث", "فراش", "سرير", "ستائر", "زربية", "منظف", "تنظيف",
        "ديكور", "غسالة", "ثلاجة", "cuisine", "mixeur", "aspirateur", "matelas", "meuble", "rideau", "tapis",
        "décoration", "robot", "friteuse",
    ),
    "health": (
        "مكمل", "علاج", "آلام", "الم", "تنحيف", "تخسيس", "أعشاب", "مفاصل", "ظهر", "طبي", "صحة", "فيتامين",
        "ركبة", "مشد", "complément", "minceur", "douleur", "vitamine", "médical", "orthopédique", "massage",
    ),
    "kids": ("أطفال", "طفل", "بيبي", "رضيع", "ألعاب", "لعبة", "مدرسية", "محفظة", "bébé", "bebe", "enfant", "jouet", "cartable"),
    "auto": ("سيارة", "سيارات", "دراجة", "موتور", "عجلات", "زيت المحرك", "voiture", "moto", "pneu", "auto", "véhicule"),
    "food": ("قهوة", "عسل", "زيت زيتون", "تمر", "حلويات", "شاي", "توابل", "مطعم", "بيتزا", "café", "miel", "dattes", "restaurant", "pizza", "gâteau"),
    "education": ("دورة", "تكوين", "مدرسة", "دروس", "شهادة", "تعلم", "كورس", "formation", "cours", "école", "ecole", "diplôme"),
    "real_estate": ("شقة", "شقق", "عقار", "فيلا", "أرض", "للبيع", "للكراء", "appartement", "immobili", "villa", "terrain", "location"),
    "services": ("خدمة", "خدمات", "تأشيرة", "فيزا", "سفر", "رحلة", "عمرة", "تأمين", "بنك", "قرض", "voyage", "visa", "omra", "assurance", "banque", "agence"),
}  # fmt: skip


@dataclass(frozen=True)
class AdClassification:
    origin: Origin
    alg_score: int
    foreign_score: int
    evidence: list[str] = field(default_factory=list)
    category: str = "other"
    delivery: bool = False
    wilayas_count: int | None = None
    delivery_nationwide: bool = False
    has_price: bool = False
    has_phone: bool = False


def _has_word(text: str, word: str) -> bool:
    return re.search(rf"(?<![\w]){re.escape(word)}(?![\w])", text) is not None


def _category(text: str) -> str:
    best, best_hits = "other", 0
    for name, words in CATEGORIES.items():
        hits = sum(1 for w in words if _has_word(text, w))
        if hits > best_hits:
            best, best_hits = name, hits
    return best


def classify_ad(
    text: str, page_name: str = "", *, blocked_pages: tuple[str, ...] | list[str] = tuple(DEFAULT_BLOCKED_PAGES)
) -> AdClassification:
    """Classify one ad from its written text and advertiser name."""
    full = clean_characters(f"{page_name}\n{text}").lower()
    digits_joined = _DIGIT_SEPARATORS.sub("", full)
    alg, foreign = 0, 0
    evidence: list[str] = []

    def add(points: int, label: str, *, is_foreign: bool = False) -> None:
        nonlocal alg, foreign
        if is_foreign:
            foreign += points
        else:
            alg += points
        evidence.append(("foreign:" if is_foreign else "alg:") + label)

    wilayas_count: int | None = None
    if match := _WILAYA_COUNT.search(full):
        wilayas_count = int(match.group(1))
        add(3 if wilayas_count in _OFFICIAL_WILAYA_COUNTS else 1, f"{wilayas_count} ولاية")
    has_price = _DINAR.search(full) is not None
    if has_price:
        add(2, "dinar")
    has_phone = False
    if _PHONE_INTERNATIONAL.search(digits_joined):
        has_phone = True
        add(3, "+213")
    elif _PHONE_LOCAL.search(digits_joined):
        # 05/06/07 + 8 digits is also the mobile format of Morocco and Saudi Arabia.
        has_phone = True
        add(1, "phone 05/06/07")
    if _COUNTRY.search(full):
        add(2, "country name")
    nationwide = _NATIONWIDE.search(full) is not None
    if nationwide:
        add(1, "all wilayas")
    if _COURIERS.search(full):
        add(2, "algerian service")
    strong = [w for w in (*_WILAYAS, *_WILAYAS_LATIN) if w not in _WEAK_WILAYAS and _has_word(full, w)]
    weak = [w for w in _WEAK_WILAYAS if _has_word(full, w)]
    if strong:
        add(2, "wilaya " + strong[0])
    elif weak:
        add(1, "place " + weak[0])
    darja = [w for w in _DARJA if _has_word(full, w)]
    if darja:
        add(min(len(darja), 2), "darja " + " ".join(darja[:3]))

    if _FOREIGN_CURRENCY.search(full):
        add(2, "currency", is_foreign=True)
    if _FOREIGN_PHONE.search(digits_joined):
        add(2, "phone code", is_foreign=True)
    if _FOREIGN_COUNTRY.search(full):
        add(1, "country name", is_foreign=True)
    if _FOREIGN_SCRIPT.search(full):
        add(2, "script", is_foreign=True)
    name = clean_characters(page_name).lower()
    blocked = [b for b in blocked_pages if b and b.lower() in name]
    if blocked:
        add(4, "blocked page " + blocked[0], is_foreign=True)
    if full.strip() and not _ARABIC.search(full) and alg == 0:
        add(1, "no arabic text", is_foreign=True)

    origin: Origin
    if blocked or (foreign >= 2 and foreign > alg):
        origin = "foreign"
    elif alg >= 2:
        origin = "algerian"
    else:
        origin = "unknown"
    return AdClassification(
        origin=origin,
        alg_score=alg,
        foreign_score=foreign,
        evidence=evidence,
        category=_category(full),
        delivery=_DELIVERY.search(full) is not None,
        wilayas_count=wilayas_count,
        delivery_nationwide=nationwide or (wilayas_count is not None and wilayas_count >= 48),
        has_price=has_price,
        has_phone=has_phone,
    )
