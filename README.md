# Smart Feedback Analyzer

Müştəri rəylərinin **tonunu** (Positive / Neutral / Negative) və **mövzusunu** (qiymət, xidmət, keyfiyyət, çatdırılma) müəyyən edən və ümumi mənzərəni rəqəmlərlə göstərən AI aləti.

> NV ProjectLab · AI Engineer qəbul tapşırığı (NVPL-AI-01)

---

## Nə edir?

- Tək rəyi və ya rəylər siyahısını (CSV / TXT) təhlil edir
- Hər rəy üçün: **ton**, **mövzular**, **etibarlılıq (confidence)**, **sarkazm** və qısa **izah**
- Ümumi statistika: ton faizləri, mövzu sayları, ən çox qeyd olunan mövzu
- Nəticəni **JSON** faylında saxlayır
- **Azərbaycan dili** əsasdır; ingilis və rus dillərini də başa düşür

Nümunə JSON çıxışı (real nəticə):

```json
{
  "text": "Çatdırılma çox gecikdi, amma məhsul keyfiyyətlidir.",
  "sentiment": "neutral",
  "topics": ["delivery", "quality"],
  "confidence": 0.9,
  "sarcasm": false,
  "language": "az",
  "reason": "The review expresses mixed feelings with late delivery and good product quality.",
  "model": "gemini-3.5-flash-lite"
}
```

## Sistemin axını

```
Rəy mətni → Təmizləmə (preprocess) → Gemini API (JSON sxemi ilə) → Yoxlama (Pydantic) → Ton + mövzu → Ümumi statistika
```

## Quraşdırma və işə salma

**1. Kitabxanaları quraşdırın** (Python 3.10+):

```bash
pip install -r requirements.txt
```

**2. API açarı.** [Google AI Studio](https://aistudio.google.com/apikey)-dan pulsuz Gemini açarı alın. `.env.example` faylını `.env` adı ilə kopyalayın və açarı yazın:

```
GEMINI_API_KEY=sizin-açarınız
GEMINI_MODEL=gemini-3.5-flash-lite
```

`.env` faylı `.gitignore`-dadır, yəni GitHub-a **yüklənmir**.

**3. İşə salın:**

```bash
# Tək rəy
python analyze.py --text "Qiymət çox bahadır, amma keyfiyyəti əladır"

# Toplu analiz (CSV-də "text" sütunu olmalıdır, və ya TXT - hər sətirdə bir rəy)
python analyze.py data/reviews.csv

# Nəticəni başqa yerə yazmaq / paralel sorğu sayını dəyişmək
python analyze.py data/reviews.csv -o results/my_run.json -w 4

# Dəqiqliyin yoxlanılması (test dəsti)
python evaluate.py              # Gemini + açar söz modeli
python evaluate.py --baseline   # yalnız açar söz modeli (pulsuz, API lazım deyil)
```

Toplu analizin nəticəsi (20 nümunə rəy, `data/reviews.csv`):

```
Reviews analyzed: 20 / 20
  positive   40.0%  (8)
  neutral    25.0%  (5)
  negative   35.0%  (7)
Most mentioned topic: quality (10)
Average confidence:   0.92
Sarcastic reviews:    2
```

## Layihənin strukturu

```
├── analyze.py          # komanda sətri aləti: tək rəy, toplu analiz, statistika, JSON
├── evaluate.py         # test dəsti üzərində dəqiqlik ölçmə
├── src/
│   ├── analyzer.py     # əsas məntiq: təmizləmə, prompt, Gemini sorğusu, yoxlama
│   ├── baseline.py     # müqayisə üçün sadə açar söz modeli
│   └── stats.py        # ümumi statistikanın hesablanması
├── data/
│   ├── reviews.csv     # 20 nümunə rəy
│   └── test_set.csv    # 20 əl ilə etiketlənmiş test rəyi
├── results/            # JSON nəticələri
├── requirements.txt
└── .env.example
```

---

## Model seçimi və səbəbi

Üç variantı nəzərdən keçirdim:

| Variant | Üstünlüyü | Çatışmazlığı |
|---|---|---|
| **Açar söz modeli** (`src/baseline.py`) | Pulsuz, sürətli, internet tələb etmir | Mənanı yox, sözləri görür: sarkazmı, inkarı ("pis deyil") və qarışıq rəyləri səhv başa düşür |
| **Hugging Face modeli** (məs. XLM-RoBERTa sentiment) | Pulsuz, lokal işləyir | Azərbaycan dili üçün öyrədilmiş hazır model azdır; mövzu üçün ayrıca model lazımdır; ~1 GB yükləmə |
| **LLM API — Gemini** ✅ | Azərbaycan dilini və konteksti başa düşür; ton, mövzu və sarkazmı bir sorğuda verir | İnternet və API açarı lazımdır; pulsuz limitlər var |

**Seçim: Google Gemini (`gemini-3.5-flash-lite`).** Səbəblər:

1. **Dil:** rəylər əsasən Azərbaycan dilindədir. LLM Azərbaycan dilini, eləcə də rus və ingilis dillərini əlavə öyrətmə olmadan başa düşür.
2. **Kontekst:** ton sözlərdən yox, mənadan asılıdır. Testdə LLM 100%, açar söz modeli isə 60% dəqiqlik göstərdi (aşağıya bax).
3. **Strukturlaşdırılmış çıxış:** Gemini-yə **JSON sxemi** veririk (Pydantic modeli). Model yalnız icazə verilən dəyərləri qaytara bilir (`positive/neutral/negative`, 4 mövzu), ona görə nəticələri kodla etibarlı şəkildə saymaq olur.
4. **Pulsuzdur:** Gemini-nin pulsuz limiti bu tapşırıq üçün kifayətdir.

**Niyə məhz Flash-Lite?** Əvvəlcə daha güclü `gemini-3.6-flash`-ı sınadım, amma:
- bir sorğu ~12 saniyə çəkirdi (Flash-Lite: ~1–2 saniyə);
- pulsuz limiti **gündə cəmi 20 sorğudur**, bu isə bir test üçün belə çatmır.

Flash-Lite test dəstində sarkazm daxil bütün tonları düzgün tapdı, ona görə daha bahalı modelə ehtiyac yoxdur. Əsas model məşğul olduqda kod avtomatik ehtiyat modellərə keçir (`gemini-3.1-flash-lite`, sonra `gemini-3.6-flash`). Hər nəticədə hansı modelin cavab verdiyi `"model"` sahəsində yazılır.

---

## Nəticənin yoxlanılması

`data/test_set.csv` faylında **20 rəy** var. Doğru cavabları (ton, mövzular, sarkazm) əl ilə yazmışam. Dəst bilərəkdən çətin hallardan ibarətdir: 4 sarkastik rəy, qarışıq rəylər, inkar ("pis deyil"), fikir bildirməyən və çox qısa rəylər, ingilis və rus dilində rəylər.

Ölçülər:
- **Ton dəqiqliyi:** tonun tam düzgün tapıldığı rəylərin payı
- **Mövzu tam uyğunluğu:** bütün mövzu siyahısının düzgün olduğu rəylərin payı
- **Mövzu F1:** hər mövzu üçün qismən bal (precision və recall birlikdə)

### Nəticələr (`python evaluate.py`)

| | Açar söz modeli | **Gemini** |
|---|---|---|
| **Ton dəqiqliyi** | 60% (12/20) | **100% (20/20)** |
| **Sarkastik rəylər** | 0/4 | **4/4** |
| Mövzu tam uyğunluğu | 90%* | 85% |
| Mövzu F1 | 0.96* | 0.94 |

\* Açar söz modelinin mövzu nəticəsi **şişirdilmişdir**: söz siyahısını məhz bu test cümlələrinə baxaraq yazmışam, yəni model "imtahan suallarını əzbərləyib". Yeni rəylərdə nəticəsi aşağı olardı. Gemini isə bu cümlələri əvvəlcədən görməyib.

Gemini-nin qarışıqlıq matrisi (sətirlər = doğru cavab, sütunlar = proqnoz):

```
              positive   neutral  negative
  positive           7         0         0
  neutral            0         6         0
  negative           0         0         7
```

### Gemini-nin səhvləri (3 ədəd, hamısı mövzu ilə bağlı)

| Rəy | Gözlənilən | Gemini | Şərh |
|---|---|---|---|
| Kuryer zəng etmədən gəldi, bağlamanı qapının ağzına qoyub getdi. | delivery | delivery, **service** | Mübahisəlidir: kuryerin davranışını xidmət də saymaq olar |
| Super keyfiyyət, bir həftəyə xarab oldu. | quality | **delivery**, quality | Səhvdir: "bir həftəyə" istifadə müddətidir, çatdırılma yox |
| Yeah, perfect, the jacket arrived without a zipper. | quality | **delivery**, quality | Səhvdir: "arrived" sözünə görə; əslində məhsul qüsurudur |

Yəni model mövzu təyin edərkən bəzən **ayrı-ayrı sözlərə** ("arrived", "həftə") çox güvənir. Promptda mövzu təriflərini daha dəqiq yazmaq (məs. "məhsulun xarab olması çatdırılma deyil") bunu yaxşılaşdıra bilər.

### Confidence (etibarlılıq) nə qədər etibarlıdır?

Confidence modelin **özünə verdiyi qiymətdir**, real ehtimal deyil. Testdə gördüklərim:
- fikir bildirməyən və qısa rəylərdə düzgün olaraq aşağıdır ("Sifariş nömrəm 45821." → 0.30, "Ok." → 0.40);
- amma 3 mövzu səhvinin hamısında 0.90 idi, yəni confidence səhvləri həmişə göstərmir;
- promptda sarkazm üçün confidence-i aşağı salmağı istədim, amma model bunu 4 sarkastik rəydən yalnız birində etdi (0.50).

Nəticə: confidence-i kobud bir siqnal kimi istifadə etmək olar, amma tam etibar etmək olmaz.

---

## Düşünmə hissəsi: sarkazm

> *"Əla, sifarişim cəmi 3 həftəyə gəldi"*: model necə səhv edə bilər və bunu necə idarə edərdiniz?

**Problem nədədir?** Sarkazmda müsbət sözlər ("Əla", "Super", "Təbriklər", "perfect") şikayət üçün işlədilir. Sözlərə baxan model (bizim açar söz modelimiz kimi) "Əla" sözünü görüb rəyi **müsbət** sayır. Testdə açar söz modeli 4 sarkastik rəyin **heç birini** düzgün tapmadı.

**Necə idarə edirəm:**

1. **Mənanı başa düşən model:** LLM cümləni bütöv oxuyur. "3 həftə" ilə "cəmi" sözünün ziddiyyətini görür: çatdırılma üçün 3 həftə çox uzundur, deməli "Əla" səmimi deyil.
2. **Promptda açıq təlimat və nümunə:** promptda sarkazmın tərifi və məhz bu nümunə var: *"Səthdəki sözlərə yox, real mənaya görə qiymət ver"*.
3. **Ayrıca `sarcasm` sahəsi:** model sarkazmı açıq şəkildə qeyd edir. Bu həm yoxlamağı asanlaşdırır, həm də statistikada sarkastik rəyləri ayrıca saymağa imkan verir.
4. **Aşağı confidence:** sarkastik və qeyri-müəyyən hallarda model confidence-i aşağı salmalıdır.
5. **Yoxlama:** test dəstinə 4 sarkastik rəy (Azərbaycan və ingilis dilində) daxil etdim. Gemini 4/4, açar söz modeli 0/4 nəticə göstərdi.

**Real məhsulda əlavə nə edərdim:**
- **İnsan yoxlaması:** confidence-i aşağı olan və ya `sarcasm: true` olan rəyləri operatora göstərmək.
- **Güclü modelə yönləndirmə:** yalnız şübhəli rəyləri daha güclü (və bahalı) modelə yenidən göndərmək.
- **Kontekst əlavə etmək:** sifarişin real çatdırılma müddəti məlumdursa (məs. 21 gün), "cəmi 3 həftə" ifadəsinin şikayət olduğu daha aydın görünür.
- **Daha böyük test dəsti:** 20 rəy kiçik nümunədir. Real şirkət rəylərindən 200–500 ədədini etiketləyib yoxlamaq lazımdır.

---

## Məhdudiyyətlər və həll etdiyim problemlər

**Məhdudiyyətlər:**
- **Test dəsti kiçikdir (20 rəy).** 100% nəticə modelin heç vaxt səhv etmədiyini sübut etmir; başqa 20 rəydə nəticə 85–95% ola bilər.
- **Etiketlər bir nəfərindir.** Bəzi hallar mübahisəlidir (kuryer: "xidmət"mi, "çatdırılma"mı?). Yaxşı olardı ki, rəyləri iki nəfər ayrı-ayrılıqda etiketləsin.
- **Nəticələr az da olsa dəyişə bilər:** LLM eyni rəyə hər dəfə tam eyni cavab verməyə bilər.
- **Məxfilik:** pulsuz Gemini planında Google sorğulardan məhsullarını yaxşılaşdırmaq üçün istifadə edə bilər. Real müştəri məlumatı üçün ödənişli plan seçilməlidir.

**İş zamanı rastlaşdığım problemlər:**

| Problem | Həll |
|---|---|
| Google serverləri yüklü olanda 503 xətası verirdi və proqram "donurdu" | Hər sorğu üçün 60 saniyə limit, artan fasilələrlə təkrar cəhd (3 → 6 → 12 s) və ehtiyat modellər |
| `gemini-3.6-flash`-ın pulsuz limiti gündə 20 sorğudur | Əsas model kimi daha sürətli `gemini-3.5-flash-lite` seçildi |
| Vergüllü rəylər CSV-də iki hissəyə bölünürdü | CSV-də hər rəy dırnaq içində yazılır |
| 20 rəyin analizi 10 dəqiqədən çox çəkirdi | 4 rəy paralel analiz olunur, nəticədə ~20 saniyə |
| Paralel işləyəndə bəzi sorğular "client has been closed" xətası verirdi | Gemini klientinin yalnız bir dəfə yaradılması üçün `threading.Lock` |

## Texnologiyalar

Python · Google Gemini API (`google-genai`) · Pydantic · python-dotenv
