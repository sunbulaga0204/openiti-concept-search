"""OpenITI-specific data: Muʿtazilī seed list, genre rules, madhhab patterns.

These are the lists from the notebook, unchanged. Edit them here or pass your own
to ``OpenITI(...)``. VERIFY the Muʿtazila list before citing it.
"""

# ---- Muʿtazila (and Muʿtazilī-leaning) seed list. VERIFY before citing. Extend freely. ----
MUTAZILA = {
    "0220AbuJacfarIskafi": "core",
    "0255Jahiz": "core",
    "0319AbuQasimKacbi": "core",
    "0384AbuHasanRummani": "core",
    "0415QadiCabdJabbar": "core",
    "0436IbnCaliBasri": "core",  # Abū al-Ḥusayn al-Baṣrī
    "0436HusaynSaymari": "core",  # Ḥanafī-Muʿtazilī jurist
    "0494HakimJushami": "core",
    "0538JarAllahZamakhshari": "core",
    "0656IbnAbiHadid": "core",
    "0436SharifMurtada": "leaning",  # Imāmī, Muʿtazilī-type kalām
    "0246QasimRassi": "leaning",  # Zaydī
    "0298HadiIlaHaqqYahya": "leaning",  # Zaydī
}

# ---- genre: tag patterns + title patterns (normalised Arabic) ----
GENRE_TAG = {
    "tafsir": r"_TAFSIR|_QURAN|علوم القرآن|التفاسير|quran-tafsir|مصادر التفسير|التفسير وعلوم|التفسير بالمأثور",
    "law": r"_FIQH|GAL@fiqh|فقه|القواعد الفقهية|السياسة الشرعية|القضاء",
    "sufi": r"GAL@sufism|_TASAWWUF|التصوف|الرقائق|_ZUHD|الزهد",  # zuhd/raqāʾiq kept as proto-Sufi; ethics (akhlāq/sulūk) excluded
}
GENRE_TAG_BLOCK = r"الغريب والمعاجم|لغة الفقه|_MACAJIM|_GHARIB|المعاجم"  # lexica tagged _FIQH: law only if the title says so
# whole words (a leading و/ب/ل/ال is allowed) or whole phrases, on normalised titles
GENRE_TITLE = {
    "tafsir": [
        "تفسير",
        "تاويل",
        "التنزيل",
        "معاني القران",
        "احكام القران",
        "اعراب القران",
        "جامع البيان",
        "الكشاف",
        "مفاتيح الغيب",
        "البحر المحيط",
    ],
    "law": [
        "فقه",
        "فتاوي",
        "فتوي",
        "نوازل",
        "احكام",
        "الفرائض",
        "مناسك",
        "القضاء",
        "الحسبه",
        "السياسه الشرعيه",
        "الخراج",
        "الاموال",
        "المدونه",
        "الام",
        "اصول",
    ],
    "sufi": [
        "تصوف",
        "الصوفيه",
        "السالك",
        "السالكين",
        "المريد",
        "المريدين",
        "الطريقه",
        "المقامات",
        "احياء علوم الدين",
        "قوت القلوب",
        "الرساله القشيريه",
        "الاولياء",
        "كرامات",
        "الزهد",
        "الرقائق",
        "المحبه",
        "الحكم العطائيه",
        "اللمع في التصوف",
        "التعرف لمذهب",
        "الرعايه لحقوق",
        "منازل السائرين",
        "عوارف المعارف",
        "الفتوحات المكيه",
        "فصوص الحكم",
    ],
}
GENRE_EXCLUDE = ["تفسير الاحلام", "تفسير احلام", "تعبير الرؤيا", "الرؤيا"]
GENRE_TITLE_EXCLUDE = {"law": ["فقه اللغه"]}

MADH_PATTERNS = [  # order matters; checked on ascii-folded labels/comments
    ("Shafii", r"shafi.?i"),
    ("Hanafi", r"hanafi|hanafite"),
    ("Maliki", r"maliki|malikite"),
    ("Hanbali", r"hanbali|hanbalite"),
    ("Zahiri", r"zahiri|zahirite"),
    ("Zaydi", r"zaydi|zaydite"),
    ("Ibadi", r"ibadi|ibadite"),
    ("Ismaili", r"isma.?il(?:i|ism)"),
    (
        "Imami",
        r"twelver|imami|ja.?fari\b|\busuli\b|akhbari",
    ),  # strict forms only: avoids names like ʿAbd al-Malik, Zayd, al-Ẓāhir
]
AFFIL_PATTERNS = [
    ("Mutazila", r"mu.?tazil"),
    ("Ashari", r"ash.?ar"),
    ("Maturidi", r"maturid"),
    ("Sufi", r"\bsufi"),
]
TAG_MADH = [
    ("Shafii", r"شافعي"),
    ("Hanafi", r"حنفي"),
    ("Maliki", r"مالكي"),
    ("Hanbali", r"حنبلي"),
    ("Zahiri", r"ظاهري"),
    ("Zaydi", r"Zaydiyya@|_ZAYDIYYA"),
    ("Ibadi", r"ShamIbadiyya@"),
    (
        "Imami",
        r"Shia@فقه الشيعة|Shia@أصول الفقه عند الشيعة|Shia@من مصادر العقائد عند الشيعة|GAL@imamis|_SHICI",
    ),
]
# Shia@ library categories are reading lists (al-Zamakhsharī's Kashshāf sits in 'تفسير عند الشيعة'): only fiqh/ʿaqīda lists count


# ---- categories ----
# The three built-in categories above are the default selection. The presets below are
# off unless the user asks for them by name. Each category: 'tags' (regex on OpenITI
# library tags) and 'titles' (whole words or phrases in normalised Arabic titles).
DEFAULT_CATEGORIES = ["tafsir", "law", "sufi"]
PRESET_CATEGORIES = {
    "hadith": {
        "label": "Hadith collections and hadith sciences",
        "tags": r"_HADITH|GAL@hadith|متون الحديث|الأجزاء الحديثية|أجزاء حديثية|كتب الحديث|_MUSTALAHAT",
        "titles": [
            "الحديث",
            "صحيح",
            "سنن",
            "مسند",
            "الموطا",
            "مصنف",
            "جامع",
            "مستدرك",
            "الاربعين",
            "علل",
            "مصطلح",
        ],
    },
    "kalam": {
        "label": "Creed and theology (ʿaqīda, kalām, firaq)",
        "tags": r"_CAQAID|_MILAL|العقيدة|العقائد|الملل",
        "titles": [
            "عقيده",
            "العقائد",
            "الاعتقاد",
            "التوحيد",
            "الملل",
            "النحل",
            "الفرق",
            "اصول الدين",
            "الكلام",
        ],
    },
    "usul": {
        "label": "Legal theory (uṣūl al-fiqh)",
        "tags": r"_USUL|أصول الفقه",
        "titles": ["اصول الفقه", "المستصفي", "الرساله", "المحصول", "البرهان في اصول", "الموافقات"],
    },
    "history": {
        "label": "History and chronicles",
        "tags": r"_TARIKH|GAL@history|GAL@historiography|التاريخ",
        "titles": ["تاريخ", "التاريخ", "الكامل في التاريخ", "البدايه والنهايه", "المنتظم", "الخطط"],
    },
    "biography": {
        "label": "Biographical dictionaries (tarājim, ṭabaqāt)",
        "tags": r"_TARAJIM|_TABAQAT|التراجم والطبقات",
        "titles": ["طبقات", "تراجم", "ترجمه", "سير", "وفيات", "الاعيان", "الاعلام", "الكني"],
    },
    "adab": {
        "label": "Adab and belles-lettres",
        "tags": r"_ADAB|الأدب والبلاغة|كتب الأدب",
        "titles": ["الادب", "العقد الفريد", "الاغاني", "المستطرف", "محاضرات"],
    },
    "lugha": {
        "label": "Lexicography and philology",
        "tags": r"_MACAJIM|_GHARIB|المعاجم|GAL@philology",
        "titles": ["لسان العرب", "معجم", "القاموس", "الصحاح", "غريب", "المعجم"],
    },
}
