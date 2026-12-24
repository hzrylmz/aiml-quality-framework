<p align="center">
  <img src="https://raw.githubusercontent.com/hzrylmz/aiml-quality-framework/main/docs/assets/banner.tr.svg" alt="aiml-quality-framework" width="100%">
</p>

<p align="center">
  <a href="https://github.com/hzrylmz/aiml-quality-framework/blob/main/README.md">🇬🇧 English</a> · <b>🇹🇷 Türkçe</b>
</p>

<p align="center">
  <a href="https://github.com/hzrylmz/aiml-quality-framework/actions/workflows/ci.yml"><img src="https://github.com/hzrylmz/aiml-quality-framework/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/aiml-quality-framework/"><img src="https://img.shields.io/pypi/v/aiml-quality-framework?color=3775A9&logo=pypi&logoColor=white" alt="PyPI"></a>
  <img src="https://img.shields.io/badge/python-3.10%20%E2%80%93%203.14-3776AB?logo=python&logoColor=white" alt="Python 3.10–3.14">
  <img src="https://img.shields.io/badge/pytest-tabanlı-0A9EDC?logo=pytest&logoColor=white" alt="pytest">
  <img src="https://img.shields.io/badge/Great%20Expectations-1.x-FF6310" alt="Great Expectations 1.x">
  <img src="https://img.shields.io/badge/scikit--learn-model%20gate-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <a href="https://github.com/hzrylmz/aiml-quality-framework/blob/main/LICENSE"><img src="https://img.shields.io/badge/lisans-MIT-22c55e" alt="MIT"></a>
</p>

<p align="center">
  <b>Modeliniz canlıya çıkmaya hazır mı?</b><br>
  Veriyi, iş kurallarını ve modeli tek bir pytest koşusunda sınayın ve<br>
  <b>🟢 GO · 🟡 KOŞULLU GO · 🔴 NO-GO</b> kararını raporlu olarak alın.
</p>

<p align="center">
  <a href="#-30-saniyede-başlayın">Hızlı başlangıç</a> •
  <a href="#-nasıl-çalışır">Nasıl çalışır</a> •
  <a href="#-kendi-projenize-uyarlayın">Uyarlama</a> •
  <a href="#-yol-haritası">Yol haritası</a>
</p>

---

## ✨ Neden?

ML projelerinde "model hazır mı?" sorusu çoğu zaman bir notebook'a bakılarak cevaplanır. **aiml-quality-framework** bu kararı tekrarlanabilir, denetlenebilir ve CI'a bağlanabilir bir sürece çevirir:

<table>
<tr>
<td width="33%" valign="top">

### 🧱 Tek komutla kurulum
`aiml-quality init` her proje klasörüne çalışmaya hazır, modüler bir test yapısı kurar. Mevcut dosyalarınızın üzerine yazmaz.

</td>
<td width="33%" valign="top">

### 📜 Kurallar YAML'da
Şema, boş değer, aralık, iş kuralı ve model eşiklerinin hepsi `gatekeeper_rules.yaml` içinde. Yeni kural eklemek için kod yazmanız gerekmez.

</td>
<td width="33%" valign="top">

### 🚦 Net karar
Her kuralın bir önemi (severity) vardır. Sonuçta bir **GO / KOŞULLU GO / NO-GO** kararı, CI için bir çıkış kodu (`0` / `10` / `1`), aşama bazlı kararları içeren tıklanabilir bir HTML rapor ve kararın dayandığı kanıt üretilir.

</td>
</tr>
<tr>
<td valign="top">

### 🧪 Veri kalitesi
Great Expectations v1.x ile şema, null, benzersizlik ve aralık kontrolleri yapılır. Kalıcı bir GX context gerekmez.

</td>
<td valign="top">

### 🤖 Model kapısı
Bootstrap güven aralıklı performans eşikleri, canlıdaki modelle karşılaştırma (genel ve segment bazlı), iş maliyeti ve eşik analizi, kalibrasyon (raporda grafikle), overfitting, PSI drift, segment ve dönem bazlı başarı, train / test çakışması ve veri sızıntısı kontrol edilir; veri rastgele ya da zamana göre bölünür. İkili, çok sınıflı ve regresyon modelleri desteklenir. Model yoksa bu testler otomatik atlanır.

</td>
<td valign="top">

### 🏗️ POM mimarisi
Testler kütüphaneleri doğrudan çağırmaz; araya validator sınıfları girer. Kütüphane değişirse yalnızca bir dosya güncellenir.

</td>
</tr>
</table>

---

## 🚀 30 saniyede başlayın

```bash
# 1) Kurulum (Python 3.10–3.14, sanal ortam önerilir)
python -m venv .venv && source .venv/bin/activate
pip install aiml-quality-framework

# 2) Yeni bir projede şablonu oluşturun
mkdir churn-quality && cd churn-quality
aiml-quality init

# 3) Örnek veriyle kalite kapısını çalıştırın
python create_sample_data.py
pytest gatekeeper/tests -v
```

> 🇹🇷 Raporlar ve terminal özeti varsayılan olarak İngilizcedir. Türkçe için `configs/gatekeeper_rules.yaml` → `report.language: tr` yapın.

Testler bittiğinde karar ve rapor yolları terminalde görünür:

```text
gatekeeper/tests/test_01_data_quality.py::test_data_quality[customer_id_unique] PASSED
gatekeeper/tests/test_02_business_rules.py::test_business_rule[no_future_dates] PASSED
gatekeeper/tests/test_03_model_gate.py::test_model_check[overfitting_gap] SKIPPED
...
============================== GATEKEEPER KARARI ===============================
Karar : GO
JSON  : reports/gatekeeper/latest_report.json
HTML  : reports/gatekeeper/latest_report.html
======================== 16 passed, 12 skipped in 1.50s ========================
```

### 🎬 Üç senaryoyu deneyin

| Komut | Sonuç |
|---|---|
| `python create_sample_data.py` → `pytest gatekeeper/tests` | 🟢 **GO**. Model henüz olmadığı için model testleri `SKIPPED` geçer. |
| `python train_sample_model.py` → `pytest gatekeeper/tests` | 🟢 **GO**. Model kontrolleri de çalışır (28 test); yalnızca canlıdaki modelle karşılaştırma, canlıda bir model olana kadar `SKIPPED` olur. |
| `python create_sample_data.py --inject-errors` → `pytest gatekeeper/tests` | 🔴 **NO-GO**. Tekrar eden ID, aralık dışı yaş ve gelecek tarih gibi hatalar yakalanır; veri zaten kapıdan geçemediği için model testleri `SKIPPED` olur. |

### 🔭 Watcher'ı deneyin

Canlıya çıktıktan sonra Watcher, canlı veriyi eğitim verisiyle karşılaştırır. Watcher ekstrası gerekir: `pip install "aiml-quality-framework[watcher]"`.

| Komut | Sonuç |
|---|---|
| `python create_sample_data.py --live` → `python -m watcher.run_monitoring` | 🟢 **OK**, çıkış kodu `0`. Aynı kitleden gelen yeni veride drift yoktur. |
| `python create_sample_data.py --live --drift` → `python -m watcher.run_monitoring` | 🔴 **CRITICAL**, çıkış kodu `1`. Müşteriler yaşlanmış ve daha çok ödüyor: `age`, `monthly_charges` gibi kolonlarda drift yakalanır. |

Evidently'nin drift raporu `reports/watcher/latest_drift_report.html`, alarmlar `latest_alerts.json` dosyasına yazılır. Zamanlanmış bir iş olarak çalıştırın (cron, Airflow, Azure ML, GitHub Actions); çıkış kodu `1` kritik alarm demektir. Her alarma bir sorumlu (`owner`) ve ilk adım (`action`) yazılabilir; alarmla birlikte basılır, böylece alarmı okuyan ne yapacağını bilir.

### 🔍 Verinizin profilini çıkarın

Yeni bir veri setiyle mi başlıyorsunuz? Önce profilini çıkarın:

```bash
aiml-quality profile                                  # proje klasöründe: dataset.path dosyasının profilini çıkarır
aiml-quality profile data/processed_data.parquet      # ya da herhangi bir .parquet / .csv dosyası
aiml-quality profile models/selected_model.pkl        # .pkl / .joblib bir model için model kartı
```

| Çıktı | Ne işe yarar |
|---|---|
| `profiling/processed_data_profile.html` | Her kolon tek bakışta: tipler, eksik değerler, üzerine gelince ayrıntı gösteren dağılım grafikleri, istatistikler ve tekrar eden ID, seyrek kategori, gelecek tarih gibi uyarılar. Karar raporuyla aynı görünümdedir. |
| `profiling/selected_model_model_card.html` | Bir model için: tipi, görevi, beklediği kolonlar, ayarlanan parametreleriyle pipeline, sınıflar, neye dayandığı (modelin kendi özellik önemi), scikit-learn sürüm kontrolü, SHA-256 parmak izi ve önerilen `model_gate` ayarları. |
| `profiling/processed_data_suggested_rules.yaml` | Gözden geçirilmeye hazır Gatekeeper kuralları (şema, eksik değer, benzersizlik, izinli değerler, aralıklar, gelecek tarihler), `gatekeeper_rules.yaml` formatında. |

Önerilen kurallar verinin **bugünkü hâlini, içindeki olası hatalarla birlikte** anlatır; bu yüzden hiçbir zaman otomatik uygulanmaz: gözden geçirip tuttuklarınızı kopyalayın. İş kuralları veriden çıkarılamaz, onları siz yazarsınız. Rapor ilk 10 satırı da içerir; kişisel veride `--no-sample` kullanın. Rapor dili projedeki `report.language` ayarını izler (`--language tr` ile de seçilebilir).

<p align="center">
  <img src="https://raw.githubusercontent.com/hzrylmz/aiml-quality-framework/main/docs/assets/profile-preview.png" alt="Veri profili önizlemesi" width="85%">
</p>

### 📊 HTML rapor

`reports/gatekeeper/latest_report.html` dosyasını herhangi bir tarayıcıda açın: karar, özet, aşama bazlı karar, son çalıştırmalar, ilgilenilmesi gerekenler, "modele bir bakış" bölümü (sonuçlardan hesaplanan özet, güven aralıklarıyla eşiklere göre performans, eşiğe göre hata maliyeti), modelin kalibrasyon grafiği, filtrelenebilir ve aranabilir tüm kontroller (bir kontrole tıklayınca grafiği açılır: segmentler, dönemler, kayma, sızıntı, canlıdakiyle karşılaştırma) ve kanıt: kararın dayandığı veri, model ve kural dosyalarının parmak izleri, git commit'i ve kütüphane sürümleri. Tek ve bağımsız bir dosyadır (internetsiz ve CI artifact'i olarak çalışır), açık / koyu temanıza uyar.

<p align="center">
  <img src="https://raw.githubusercontent.com/hzrylmz/aiml-quality-framework/main/docs/assets/report-preview.png" alt="HTML karar raporu önizlemesi" width="85%">
</p>

<details>
<summary><b>📄 Markdown sürümü</b> (isteğe bağlı, <code>formats: [json, html, md]</code>)</summary>

> # Gatekeeper Karar Raporu: churn-model
>
> **Karar: 🔴 NO-GO**
>
> | Toplam | Başarılı | Başarısız | Hata | Atlanan |
> |---:|---:|---:|---:|---:|
> | 25 | 8 | 7 | 0 | 10 |
>
> ## 🔴 Engelleyici ihlaller (NO-GO)
>
> - **customer_id_unique** (`data_quality`): 6 beklenmeyen değer (%0.30); örnek: ['C000001', 'C000001', …]
> - **age_range** (`data_quality`): 10 beklenmeyen değer (%0.50); örnek: [150, 150, 150, …]
> - **activity_after_signup** (`business_rules`): 11/2000 satır ihlal (%0.55, izin verilen %0.00)
> - **no_future_dates** (`business_rules`): 3/2000 satır ihlal (%0.15, izin verilen %0.00)
>
> ## 🟡 Koşullu ihlaller (KOŞULLU GO)
>
> - **income_mostly_present** (`data_quality`): 339 beklenmeyen değer (%16.95)
> - **contract_type_allowed** (`data_quality`): 20 beklenmeyen değer (%1.00); örnek: ['weekly', …]
> - **test_example_inline_rule_tenure_consistency** (`business_rules`): 11 satırda tenure_months tarih aralığıyla tutarsız
>
> ## ⏭️ Atlanan testler (karara etki etmez)
>
> - **test_performance_threshold** (`model_gate`): data_quality/business_rules has NO-GO failures (customer_id_unique, age_range, …)
> - … ve aynı sebeple diğer 9 model testi

</details>

---

## 🧭 Nasıl çalışır

Framework iki **bağımsız** hattan oluşur:

```mermaid
flowchart LR
    subgraph PRE["🛡️ GATEKEEPER · prod öncesi"]
        direction TB
        D[(Veri<br/>parquet)] --> DQ[Veri kalitesi<br/>Great Expectations]
        D --> BR[İş kuralları<br/>pandas]
        M[(Model<br/>.pkl)] --> MG[Model kapısı<br/>scikit-learn]
        DQ & BR & MG --> DE{Karar<br/>motoru}
        DE --> R[/HTML + JSON rapor/]
    end

    subgraph POST["🔭 WATCHER · prod sonrası"]
        direction TB
        L[(Canlı veri)] --> EV[Drift izleme<br/>Evidently]
        EV --> A[/Alarmlar/]
    end

    PRE -- "🟢 GO" --> DEPLOY([🚀 Canlıya çıkış]) --> POST
```

| | 🛡️ Gatekeeper (prod öncesi) | 🔭 Watcher (prod sonrası) |
|---|---|---|
| **Soru** | Model ve veri canlıya çıkabilir mi? | Canlıdaki model bozuluyor mu? |
| **Ne zaman** | CI/CD'de, her model veya veri güncellemesinde | Zamanlanmış görevle (ör. her gün) |
| **Araçlar** | Great Expectations, pandas, scikit-learn | Evidently AI |
| **Kurallar** | `configs/gatekeeper_rules.yaml` | `configs/watcher_alerts.yaml` |
| **Çıktı** | GO / KOŞULLU GO / NO-GO raporu | Drift alarmları |
| **Durum** | ✅ Hazır | ✅ Hazır (bildirimler [yol haritasında](#-yol-haritası)) |

### 🚦 Karar mantığı

Her kuralın bir `severity` değeri vardır: `NO-GO` (engelleyici) veya `KOŞULLU GO` (onayla geçilebilir). YAML'da `KOŞULLU GO` veya İngilizce karşılığı `CONDITIONAL GO` yazılabilir.

```mermaid
flowchart TD
    S([Testler bitti]) --> Q1{NO-GO severity'li<br/>başarısız test var mı?}
    Q1 -- Evet --> NOGO[🔴 NO-GO]
    Q1 -- Hayır --> Q2{KOŞULLU GO severity'li<br/>başarısız test var mı?}
    Q2 -- Evet --> CGO[🟡 KOŞULLU GO]
    Q2 -- Hayır --> GO[🟢 GO]

    style NOGO fill:#450a0a,stroke:#ef4444,color:#fecaca
    style CGO fill:#422006,stroke:#eab308,color:#fef08a
    style GO fill:#052e16,stroke:#22c55e,color:#bbf7d0
```

Ek kurallar:

- **SKIPPED** testler kararı etkilemez, raporda not olarak listelenir.
- Severity değeri tanımsız olan bir test başarısız olursa güvenli tarafta kalınır ve test `NO-GO` sayılır.
- Çalışamayan bir kontrol (veri dosyası yok, kolon adı yanlış yazılmış, setup / teardown / toplama hatası) severity değeri ne olursa olsun `NO-GO` sayılır. Ölçülemeyen bir değer (ör. tek sınıflı veride AUC) hiçbir zaman geçmiş sayılmaz.
- Yeni model canlıdaki modelden kötü olmamalıdır (`production_comparison`); bu kontrol `models/production_model.pkl` oluşana kadar `SKIPPED` olur.
- Performans eşikleri ve canlıdaki modelle karşılaştırma, %95 bootstrap güven aralığının kötümser ucuna göre değerlendirilir (`confidence`); küçük ya da şanslı bir test seti geçemez.
- Test satırları eğitim verisinde de bulunmamalıdır (`train_test_overlap`, `customer_id`'ye göre); yoksa test skorları olduğundan iyi görünür.
- Veri güncel olmalıdır: en yeni `last_activity_date` en fazla 30 gün önce olmalı (`freshness`, `KOŞULLU GO`).
- Veri kalitesi veya iş kurallarında `NO-GO` ihlali varsa model testleri `SKIPPED` olur (`model_gate.require_data_go`, varsayılan olarak açık). `KOŞULLU GO` ihlalleri model testlerini engellemez.
- **Kısmi koşu** (`-k`, `-m`, tek dosya veya tek test, `-x`) `KISMİ KOŞU` olarak işaretlenir ve `partial_report.*` dosyasına yazılır; `latest_report.*` dosyasının yerini hiçbir zaman almaz.

### 🏗️ Page Object Model katmanları

```mermaid
flowchart LR
    Y[📜 YAML kuralı] --> T[🧪 pytest testi<br/>+ severity marker]
    T --> V[🧩 Validator<br/>GX · Business · Model]
    V --> L[📚 Kütüphane<br/>GX · pandas · sklearn]
    V -. ValidationResult .-> H[🪝 conftest hook]
    H --> E[⚖️ DecisionEngine] --> RP[📄 Rapor]
```

Testler yalnızca şu üç şeyi yapar: kuralı validator'a verir, sonucu kaydeder ve doğrular. Kütüphane çağrılarının tamamı validator sınıflarının içindedir.

---

## 📂 Oluşturulan proje yapısı

```
.
├── configs/
│   ├── gatekeeper_rules.yaml      # 📜 TÜM kurallar: GX, iş kuralları, model eşikleri
│   ├── watcher_alerts.yaml        # 🔔 Drift alarm kuralları
│   └── examples/                  # regresyon / çok sınıflı modeller için model_gate
├── shared/
│   ├── config_loader.py           # YAML okuma, proje kökü
│   ├── data_loader.py             # Parquet okuyucu
│   ├── decision_engine.py         # ⚖️ GO / KOŞULLU GO / NO-GO + rapor dosyaları
│   └── html_report.py             # 📊 Bağımsız HTML rapor
├── gatekeeper/
│   ├── rules.py                   # YAML → pytest parametreleri
│   ├── validators/                # 🧩 "Page Object" katmanı
│   │   ├── gx_validator.py        #    Great Expectations v1.x
│   │   ├── business_validator.py  #    pandas + @register özel kurallar
│   │   ├── model_validator.py     #    scikit-learn + PSI
│   │   └── result.py              #    Ortak ValidationResult
│   └── tests/
│       ├── conftest.py            # 🪝 Fixture'lar + karar motoru hook'ları
│       ├── test_01_data_quality.py
│       ├── test_02_business_rules.py
│       └── test_03_model_gate.py  # Model yoksa otomatik SKIPPED
├── watcher/
│   ├── monitors/drift_monitor.py  # 🔭 Evidently drift raporu + alarmlar
│   └── run_monitoring.py
├── data/                          # processed_data.parquet, live/current_batch.parquet
├── models/                        # selected_model.pkl
├── reports/gatekeeper/            # 📄 latest_report.html / .json (her çalıştırmada üzerine yazılır)
├── reports/watcher/               # 📄 latest_drift_report.html / latest_alerts.json
├── profiling/                     # 🔍 aiml-quality profile çıktısı (git'e girmez)
├── create_sample_data.py          # Örnek churn verisi (--inject-errors, --live, --live --drift)
├── train_sample_model.py          # Örnek sklearn modeli
├── pytest.ini
├── requirements.txt
└── .aiml-quality.json            # aiml-quality upgrade için parmak izleri (commit edin)
```

---

## 🔧 Kendi projenize uyarlayın

<details open>
<summary><b>1️⃣ Veriyi bağlayın</b></summary>

`configs/gatekeeper_rules.yaml` → `dataset.path` alanına Parquet dosyanızın yolunu yazın ve kolon adlarını kendi verinize göre düzenleyin. Raporları Türkçe almak için `report.language: tr` yapın.

</details>

<details>
<summary><b>2️⃣ Veri kalitesi kuralı ekleyin (Great Expectations)</b></summary>

`expectation` alanına [GX expectation](https://greatexpectations.io/expectations/) adını snake_case olarak yazın. `kwargs` doğrudan expectation sınıfına geçirilir.

```yaml
data_quality:
  - name: email_format
    expectation: expect_column_values_to_match_regex
    kwargs: { column: email, regex: "^[^@]+@[^@]+\\.[^@]+$" }
    severity: KOŞULLU GO
```

</details>

<details>
<summary><b>3️⃣ İş kuralı ekleyin (pandas)</b></summary>

**İfade kuralı.** Yalnızca YAML yeterlidir:

```yaml
business_rules:
  - name: discount_not_above_price
    type: expression
    when: "discount > 0"              # opsiyonel ön filtre
    rule: "discount <= price"
    max_violation_ratio: 0.0
    severity: NO-GO
```

**Özel Python kuralı.** Önce `gatekeeper/validators/business_validator.py` içinde fonksiyonu tanımlayın:

```python
@BusinessValidator.register("monotonic_dates")
def monotonic_dates(df, column):
    return df[column].diff().dt.days.fillna(0) >= 0   # satır bazlı True/False
```

Sonra YAML'dan çağırın:

```yaml
  - name: order_dates_monotonic
    type: custom
    function: monotonic_dates
    params: { column: order_date }
    severity: KOŞULLU GO
```

Hazır özel kurallar: `no_future_dates` (ileri tarih yok), `valid_dates` (dolu değerler gerçekten tarih), `min_class_ratio` (sınıf dengesi) ve `freshness` (en yeni kayıt en fazla `max_age_days` gün önce olmalı; takılan bir ETL'i ya da yeni diye gelen eski bir dosyayı yakalar).

</details>

<details>
<summary><b>4️⃣ Modeli bağlayın</b></summary>

Eğitilmiş modelinizi `models/selected_model.pkl` olarak kaydedin. Model, scikit-learn uyumlu olmalıdır (`predict`, sınıflandırma için `predict_proba`). Kategorik dönüşümleri içeren bir `Pipeline` önerilir; `train_sample_model.py` örnek olarak kullanılabilir.

```python
import pickle
with open("models/selected_model.pkl", "wb") as f:
    pickle.dump(model, f)
```

Model kontrolleri `model_gate.checks` altında tanımlanır:

| `type` | Ne kontrol eder | Örnek parametreler |
|---|---|---|
| `performance` | Test setinde metrik eşikleri; `confidence` verilirse bootstrap güven aralığının kötümser ucunda | `min: {roc_auc: 0.7}`, `max: {brier: 0.2}`, `confidence: 0.95` |
| `train_test_gap` | Overfitting: train'den test'e göreli düşüş | `metrics: [roc_auc]`, `max_relative_degradation: 0.15` |
| `feature_drift` | Train ile test arasında özellik dağılımı farkı (PSI) | `max_psi: 0.2` |
| `label_drift` | Hedef dağılımı farkı (PSI) | `max_psi: 0.1` |
| `period_performance` | Test setindeki her dönemde (ay, çeyrek, yıl) başarı sınırı; ortalama iyi olsa da son aylarda kötüleşen modeli yakalar | `metric: roc_auc`, `min_value: 0.6`, `period: M` (veya `Q`, `Y`) |
| `segment_performance` | Her kategori segmentinde başarı sınırı | `metric: roc_auc`, `min_value: 0.6` veya `metric: mae`, `max_value: 15`, `columns: [region]` |
| `leakage` | Tek başına hedefi aşırı iyi tahmin eden kolon | `max_single_feature_auc: 0.95` |
| `train_test_overlap` | Test verisindeki satırlar veya ID'ler eğitim verisinde de var mı (contamination)? `id_columns` verilmezse satırın tamamı karşılaştırılır | `id_columns: [customer_id]`, `max_overlap_ratio: 0.0` |
| `business_cost` | Canlıda kullanılacak eşikte modelin hatalarının maliyeti (yalnızca ikili). Model, "kimseye aksiyon alma" ve "herkese aksiyon al" stratejilerinden ucuz olmalı; raporda en düşük maliyetli eşik gösterilir | `cost_false_positive: 10`, `cost_false_negative: 30`, `threshold: 0.3`, `max_cost_per_row` |
| `calibration` | Tahmin edilen olasılıklar gözlenen oranlarla örtüşüyor mu (ECE, yalnızca ikili); HTML raporda grafik olarak çizilir | `max_ece: 0.05`, `bins: 10` |
| `production_comparison` | Yeni model, aynı test verisinde canlıdaki modelden kötü mü? Canlıda model yokken atlanır | `metrics: [roc_auc]`, `max_relative_degradation: 0.02`, `production_model_path`, `confidence: 0.95` (iki model aynı örneklemlerle karşılaştırılır), `segments: [contract_type]` (genel skor iyi olsa da açıkça kötüleşen segmenti yakalar) |

Desteklenen metrikler: `accuracy`, `balanced_accuracy`, `precision`, `recall`, `f1`, `f1_macro`, `roc_auc`, `log_loss`, `brier`, `r2`, `mae`, `rmse`, `mape`.

```yaml
model_gate:
  checks:
    - name: test_performance_threshold
      type: performance
      params:
        min: { accuracy: 0.75, roc_auc: 0.80 }
      severity: NO-GO
```

**Regresyon ve çok sınıflı modeller.** `task_type` alanını `regression` veya `multiclass` yapın. Hazır örnekler `configs/examples/` klasöründedir: `regression.yaml` (`monthly_charges` tahmini) ve `multiclass.yaml` (`contract_type` tahmini). Denemek için `gatekeeper_rules.yaml` içindeki `model_gate` bölümünü örnekteki blokla değiştirin, ardından `python train_sample_model.py` ve `pytest gatekeeper/tests` çalıştırın. Çok sınıflıda `precision`, `recall` ve `f1` makro ortalamayla, `roc_auc` one-vs-rest olarak hesaplanır. Modele uymayan bir metrik (ör. regresyonda `roc_auc`) anlaşılır bir hatayla reddedilir. `leakage` kontrolü yalnızca ikili sınıflandırmada çalışır.

**Canlıdaki modelle karşılaştırma.** Bir sürüm canlıya çıktıktan sonra o modeli `models/production_model.pkl` olarak kopyalayın (`cp models/selected_model.pkl models/production_model.pkl`). Sonraki her model aynı test verisinde onunla karşılaştırılır; belirtilen paydan (varsayılan %2) fazla kötüyse karar NO-GO olur. Sabit eşikleri geçen ama canlıdakinden kötü olan bir model böylece yakalanır.

Train ve test verisi ayrı dosyalardaysa `model_gate.train_path` ve `model_gate.test_path` alanlarını doldurun. Boş bırakılırsa veri `test_size` ve `random_state` değerlerine göre rastgele bölünür. `model_gate.time_column` bir tarih kolonu olarak verilirse veri zamana göre bölünür: en yeni `test_size` kadar satır test olur, eğitim satırlarının hepsi daha eskidir. Model gerçekte de geçmişle eğitilip gelecekte kullanılır; rastgele bölme zamanla değişeni gizleyebilir.

Yeni bir kontrol tipi eklemek için `model_validator.py` içinde bir fonksiyon yazıp `@ModelValidator.register("tip_adi")` ile kaydedin. Fonksiyon `(başarılı_mı, mesaj, detaylar)` döndürmelidir.

> ⚠️ `pickle` dosyaları yüklenirken kod çalıştırabilir. Yalnızca güvendiğiniz kaynaktan gelen modelleri kullanın.

</details>

<details>
<summary><b>5️⃣ CI'a bağlayın (GitHub Actions)</b></summary>

```yaml
- run: pip install aiml-quality-framework
- run: pytest gatekeeper/tests -v
- uses: actions/upload-artifact@v4
  if: always()
  with:
    name: gatekeeper-report
    path: reports/gatekeeper/
```

> Çıkış kodu kararı verir: `0` = GO, `1` = NO-GO, `10` = KOŞULLU GO. Pipeline buna göre deploy eder, durur ya da onay bekler. `2`–`5` pytest'in kendi hatalarıdır (yarıda kesilme, kullanım hatası, test bulunamadı gibi). Karar ayrıca `reports/gatekeeper/latest_report.json` → `decision` alanında, rapor dilinden bağımsız olarak `GO`, `CONDITIONAL GO` veya `NO-GO` olarak yazılır.
>
> KOŞULLU GO'da devam edip onayı sonraki adıma bırakmak için: `pytest gatekeeper/tests || [ $? -eq 10 ]`

</details>

---

## ⌨️ CLI

| Komut | Açıklama |
|---|---|
| `aiml-quality init` | Şablonu bulunulan klasöre kopyalar |
| `aiml-quality init <klasör>` | Şablonu belirtilen klasöre kopyalar (yoksa oluşturur) |
| `aiml-quality init --force` | Var olan dosyaların üzerine yazar. Bu seçenek olmadan mevcut dosyalar korunur ve uyarı verilir. |
| `aiml-quality upgrade` | Eski bir sürümle oluşturulmuş projeyi günceller: hiç değiştirmediğiniz framework dosyaları yenilenir, değiştirdikleriniz korunur (yeni sürüm yanına `<dosya>.new` olarak yazılır), `configs/*.yaml` dosyalarına hiç dokunulmaz. `--dry-run` önce planı gösterir. |
| `aiml-quality profile` | Proje klasöründe: `configs/gatekeeper_rules.yaml` içindeki `dataset.path` dosyasının profilini `profiling/` klasörüne çıkarır |
| `aiml-quality profile <dosya>` | Herhangi bir `.parquet` / `.csv` dosyasının profilini `profiling/` klasörüne çıkarır: HTML rapor ve önerilen kurallar |
| `aiml-quality profile models/selected_model.pkl` | `.pkl` / `.pickle` / `.joblib` bir model için model kartı (yalnızca güvendiğiniz modelleri yükleyin) |
| `aiml-quality profile <dosya> --no-sample` | Aynısı, raporda ilk 10 satır olmadan |
| `aiml-quality --version` | Sürümü gösterir |

### 📦 Kurulum seçenekleri

| Komut | Ne kurar |
|---|---|
| `pip install aiml-quality-framework` | Gatekeeper: pytest, pandas, numpy, pyarrow, pyyaml, great_expectations, scikit-learn |
| `pip install "aiml-quality-framework[watcher]"` | Yukarıdakilere ek olarak Evidently (Watcher için). Evidently 0.7 henüz pandas 3'ü desteklemediği için `pandas<3` de kurulur. |

---

## 🗺️ Yol haritası

- [x] Gatekeeper: veri kalitesi, iş kuralları, model kapısı
- [x] GO / KOŞULLU GO / NO-GO karar motoru
- [x] Filtreli ve çalıştırma geçmişli bağımsız HTML rapor
- [x] `aiml-quality init` CLI
- [x] İngilizce ve Türkçe raporlar
- [x] Önerilen Gatekeeper kurallarıyla veri profili
- [x] Watcher: Evidently AI ile drift raporu ve alarm eşikleri
- [ ] Watcher: Teams / e-posta bildirimleri
- [x] Gatekeeper: Kalibrasyon kontrolü ve grafiği
- [x] Gatekeeper: Canlıdaki modelle karşılaştırma
- [x] Modelin kendi özellik önemini gösteren model kartı
- [x] Mevcut projeler için `aiml-quality upgrade`
- [ ] Gatekeeper: Modelden bağımsız açıklanabilirlik (permutation importance / SHAP)
- [x] Regresyon ve çok sınıflı modeller için örnek konfigürasyonlar
- [x] Karara göre çıkış kodu (0 GO, 1 NO-GO, 10 KOŞULLU GO)
- [x] Bootstrap güven aralıkları ve canlıdaki modelle eşleştirilmiş karşılaştırma
- [x] Train / test çakışması, güncellik (freshness) ve tarih geçerliliği kontrolleri
- [x] Zamana göre bölme ve dönem bazlı performans
- [x] Segment bazlı champion-challenger
- [x] İş maliyeti ve eşik analizi
- [x] Her raporda kanıt (parmak izleri, git commit'i, sürümler) ve aşama bazlı karar
- [x] Watcher: alarm sahibi ve aksiyonu
- [x] HTML raporda kontrol bazlı grafikler, maliyet eğrisi ve ölçümlerden hesaplanan özet
- [ ] Watcher: her yeni veri partisinde veri kalitesi kuralları
- [ ] Forecasting: horizon bazlı rolling backtest

## 🛠️ Geliştirme

```bash
git clone https://github.com/hzrylmz/aiml-quality-framework.git
cd aiml-quality-framework
python -m venv .venv && source .venv/bin/activate
pip install -e .
pytest                      # birim testleri; Watcher uçtan uca testi için ayrıca: pip install -e ".[watcher]"
```

Şablonun kendisi `aiml_quality/template/` altındadır. Burada yaptığınız değişiklikler, bir sonraki `aiml-quality init` çalıştırmasında yeni projelere kopyalanır.

## 📄 Lisans

[MIT](https://github.com/hzrylmz/aiml-quality-framework/blob/main/LICENSE)
