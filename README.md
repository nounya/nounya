# Algerian AI Advertising Voice Studio

منصة لإنتاج أصوات إعلانية باللهجة الجزائرية، مبنية على Habibi-TTS ALG.

## الحالة

| المرحلة | الحالة |
|---|---|
| 1. التدقيق التقني | منجز: [`docs/01_technical_audit.md`](docs/01_technical_audit.md) |
| 2. تشغيل النموذج الأصلي | الكود منجز ومجرَّب على CPU. قياسات GPU تنتظر تشغيل الدفتر على Colab |
| 3. هندسة البيانات | مدقّق الجدول والمقاطع منجز: [`docs/02_labeling_guide.md`](docs/02_labeling_guide.md). التقطيع والتفريغ لم يبدآ |
| 3ب. جلب إعلانات الجزائر | الأداة منجزة ومجرَّبة محلياً، لم تُشغَّل بعد على فيسبوك الحقيقي: [`docs/03_ads_collection.md`](docs/03_ads_collection.md) |
| 6. محرك النصوص الجزائرية | نسخة أولى منجزة ومختبرة |
| 4، 5، 7–10 | لم تبدأ |

## ما الموجود

```
ai_engine/
  text_processing/   محرك النصوص: أرقام، أسعار، فرنسية، Arabizi، توحيد الإملاء، التقطيع
  habibi_adapter/    تشغيل النموذج الأصلي (نسخة مثبّتة، تحميل مرة واحدة)
  inference/         واجهة TTSEngine المستقلة عن النموذج + دمج المقاطع بالوقفات
  evaluation/        مجموعة نصوص الاختبار الثابتة (16 نصاً إعلانياً)
data_collection/     جلب إعلانات الجزائر من مكتبة إعلانات Meta، فلترتها، واستخراج الصوت
training/
  scripts/run_baseline.py                 تشغيل مجموعة الاختبار وقياس الأداء
  notebooks/01_baseline_inference.ipynb   نفس الشيء على Colab
  dataset/                                جدول التوسيم ومدقّق جودة البيانات
tests/               111 اختباراً
```

## اكتب كما تشاء، والمحرك يوحّد

الدارجة بلا إملاء موحّد، والنموذج ينطق ما يقرأ حرفاً بحرف. بدل أن يلتزم الكاتب بقواعد:

1. كل كلمة تُردّ إلى مفتاح إملائي واحد («ثلاثة»، «تلاتة»، «تلاته» لها نفس المفتاح).
2. تُكتب بالشكل المعتمد في القاموس.
3. لهجة الصوت المختار تحدد الشكل النهائي (صوت عاصمي ينطق «تلاتة» أياً كان ما كُتب).

```bash
python -m ai_engine.text_processing "تلاته كيلو ب 3800 دج عند Condor" --dialect algiers
# تلاتة كيلو ب تلات آلاف وتمنمية دينار عند كوندور
```

كل تغيير يُعرض في قائمة، والكلمات التي خمّنها المحرك تُعلَّم للمراجعة.

### إضافة نطق خاص لعلامة تجارية

```python
from ai_engine.text_processing import AlgerianTextNormalizer, PronunciationDictionary

dictionary = PronunciationDictionary.default()
dictionary.add("Zinou Phone", "زينو فون", "brand")
dictionary.save("my_dictionary.json")
AlgerianTextNormalizer(dictionary=dictionary).normalize("عند Zinou Phone").text
```

### بناء قاموس الإملاء من نصوص التدريب

```python
from ai_engine.text_processing import SpellingLexicon

lexicon, report = SpellingLexicon.from_corpus(transcripts)  # الأكثر تكراراً يصبح المعتمد
lexicon.save("spelling_lexicon.json")
report.conflicts  # كلمات لم يُحسم شكلها، لمراجع جزائري
```

بهذا يكون الإملاء المطبّق عند التوليد هو نفسه الذي تدرّب عليه النموذج.

## التشغيل

```bash
pip install -e .            # محرك النصوص والاختبارات، بدون GPU
pytest

pip install -e ".[tts]"     # مع النموذج. torch و torchaudio يجب أن يكونا بنفس الإصدار
python training/scripts/run_baseline.py --out storage/baseline/original \
    --ref-audio reference.wav --ref-text "النص المنطوق في المقطع بالضبط"
```

## حدود معروفة

- قواعد تحويل الفرنسية و Arabizi تقريبية؛ القواميس (`ai_engine/text_processing/data/`)
  هي المرجع وتحتاج مراجعة جزائرية.
- ملفا اللهجة الوهرانية والقسنطينية فارغان حتى يملأهما مراجع من المنطقة.
- لم تُعالج بعد: الأوقات (9h30)، التواريخ، الأعداد الترتيبية.
- العدد قبل المعدود يُنطق كاملاً («ثلاثة محلات») لا مختصراً («ثلث محلات»).
- المقطع المرجعي المرفق مع Habibi للتقييم فقط، لا للإنتاج التجاري.
- الترخيص التجاري للنموذج غير محسوم (انظر التدقيق، القسم 7).
