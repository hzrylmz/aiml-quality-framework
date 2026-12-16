# aiml-quality-framework

AI/ML projeleri için **pytest tabanlı kalite kapısı** şablonu üreten Python paketi.

Tek komutla (`aiml-quality init`) herhangi bir proje klasörüne iki hattan oluşan bir test otomasyon yapısı kurar:

- **Gatekeeper**: Canlı öncesi kalite kapısı. Veri kalitesi (Great Expectations), iş kuralları (Pandas) ve model kalitesi (scikit-learn: performans, overfitting, drift, segment, sızıntı) kontrollerini çalıştırır, sonunda **GO / KOŞULLU GO / NO-GO** kararı verir.
- **Watcher**: Canlı sonrası izleme. Evidently AI ile drift izleme için hazır bir iskelettir (opsiyonel kurulum: `[watcher]`).

| | Gatekeeper (prod öncesi) | Watcher (prod sonrası) |
|---|---|---|
| Soru | Model ve veri canlıya çıkabilir mi? | Canlıdaki model bozuluyor mu? |
| Ne zaman | CI/CD'de, her model veya veri güncellemesinde | Zamanlanmış görevle (ör. her gün) |
| Araçlar | Great Expectations, pandas, scikit-learn | Evidently AI |
| Kurallar | `configs/gatekeeper_rules.yaml` | `configs/watcher_alerts.yaml` |
| Çıktı | GO / KOŞULLU GO / NO-GO raporu | Drift alarmları |
| Durum | ✅ Hazır | 🚧 İskelet (yol haritasında) |

Kurallar koddan ayrıdır: tümü `configs/gatekeeper_rules.yaml` içinde yönetilir. Yeni kural eklemek için test kodu yazmak gerekmez.

---

## Gereksinimler

- Python **3.10 – 3.14**
- Bir sanal ortam (venv) kullanmanız önerilir.

## Kurulum

```bash
# 1) Sanal ortam oluşturun (Python 3.10–3.12)
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# 2) Paketi GitHub'dan kurun. Tüm bağımlılıklar otomatik yüklenir
#    (pytest, pandas, numpy, pyarrow, pyyaml, great_expectations, scikit-learn).
pip install "git+https://github.com/<KULLANICI>/aiml-quality-framework.git"

# Watcher (canlı sonrası izleme) için Evidently ile birlikte:
pip install "aiml-quality-framework[watcher] @ git+https://github.com/<KULLANICI>/aiml-quality-framework.git"
```

Geliştirme için (kaynak koddan, düzenlenebilir kurulum):

```bash
git clone https://github.com/<KULLANICI>/aiml-quality-framework.git
cd aiml-quality-framework
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e .
pytest                               # CLI testleri
```

## Kullanım

```bash
mkdir churn-quality && cd churn-quality
aiml-quality init                    # şablonu bulunulan klasöre kopyalar

python create_sample_data.py         # örnek veri: data/processed_data.parquet
pytest gatekeeper/tests -v           # kalite kapısını çalıştırır
```

Çıktının sonunda karar ve rapor yolları görünür:

```
============================ GATEKEEPER KARARI =============================
Karar : GO
JSON  : reports/gatekeeper/gatekeeper_report_20261216_101500.json
MD    : reports/gatekeeper/gatekeeper_report_20261216_101500.md
```

Her çalıştırmanın raporu zaman damgalı olarak saklanır. En son rapora her zaman `reports/gatekeeper/latest_report.{json,md}` yolundan ulaşabilirsiniz.

### CLI seçenekleri

| Komut | Açıklama |
|---|---|
| `aiml-quality init` | Şablonu bulunulan klasöre kopyalar |
| `aiml-quality init <klasör>` | Şablonu belirtilen klasöre kopyalar (yoksa oluşturur) |
| `aiml-quality init --force` | Var olan dosyaların üzerine yazar. Bu seçenek olmadan mevcut dosyalar korunur ve uyarı verilir. |
| `aiml-quality --version` | Sürümü gösterir |

### Senaryoları deneyin

| Komut | Beklenen sonuç |
|---|---|
| `python create_sample_data.py` → `pytest gatekeeper/tests` | 🟢 **GO**, model testleri SKIPPED |
| `python train_sample_model.py` → `pytest gatekeeper/tests` | 🟢 **GO**, model testleri aktif (performans, overfitting, drift, segment, sızıntı) |
| `python create_sample_data.py --inject-errors` → `pytest gatekeeper/tests` | 🔴 **NO-GO** (tekrar eden ID, aralık dışı yaş, gelecek tarih…) |

---

## Oluşturulan proje yapısı

```
.
├── configs/
│   ├── gatekeeper_rules.yaml      # TÜM kurallar: GX, iş kuralları, model eşikleri
│   └── watcher_alerts.yaml        # Drift alarm şablonu (Evidently için)
├── shared/
│   ├── config_loader.py           # YAML okuma, proje kökü
│   ├── data_loader.py             # Parquet okuyucu
│   └── decision_engine.py         # GO / KOŞULLU GO / NO-GO + JSON & MD rapor
├── gatekeeper/
│   ├── rules.py                   # YAML → pytest parametreleri
│   ├── validators/                # "Page Object" katmanı: kütüphane çağrıları burada
│   │   ├── gx_validator.py        # Great Expectations v1.x sarmalayıcı
│   │   ├── business_validator.py  # Pandas iş kuralları + @register ile özel kurallar
│   │   ├── model_validator.py     # Model kontrolleri (scikit-learn + PSI)
│   │   └── result.py              # Ortak ValidationResult
│   └── tests/                     # Testler sadece validator'ları çağırır
│       ├── conftest.py            # Fixture'lar + karar motoru hook'ları
│       ├── test_01_data_quality.py
│       ├── test_02_business_rules.py
│       └── test_03_model_gate.py  # Model yoksa otomatik SKIPPED
├── watcher/
│   ├── monitors/drift_monitor.py  # Evidently entegrasyonu için iskelet
│   └── run_monitoring.py          # Zamanlanmış görev giriş noktası
├── data/                          # processed_data.parquet
├── models/                        # selected_model.pkl
├── reports/gatekeeper/            # Karar raporları
├── create_sample_data.py          # Örnek churn verisi (--inject-errors ile hatalı)
├── train_sample_model.py          # Örnek sklearn modeli → models/selected_model.pkl
├── pytest.ini
└── requirements.txt
```

### Mimari: Page Object Model disiplini

Test dosyaları GX, Pandas veya scikit-learn'ü doğrudan çağırmaz. Her kütüphane bir **validator** sınıfı içinde kapsüllenir. Testler yalnızca şu üç şeyi yapar: kuralı validator'a verir, sonucu kaydeder ve doğrular.

```
YAML kuralı ──► test (pytest.param + severity marker) ──► Validator ──► GX / Pandas / scikit-learn
                                                              │
                                       ValidationResult ◄─────┘
                                              │
              conftest hook ──► DecisionEngine ──► reports/gatekeeper/*.json + *.md
```

Kütüphane sürümü değiştiğinde yalnızca ilgili validator güncellenir. Testler ve kurallar aynı kalır.

---

## Karar mantığı

Her kuralın bir `severity` değeri vardır:

| Severity | Kural başarısız olursa |
|---|---|
| `NO-GO` | Canlıya çıkış **engellenir** |
| `KOŞULLU GO` | İhlal raporlanır, onayla canlıya çıkılabilir |

Nihai karar şu sırayla verilir:

1. En az bir `NO-GO` kuralı başarısız olduysa karar 🔴 **NO-GO** olur.
2. Yalnızca `KOŞULLU GO` kuralları başarısız olduysa karar 🟡 **KOŞULLU GO** olur.
3. Başarısız kural yoksa karar 🟢 **GO** olur.

Ek kurallar:

- **SKIPPED** testler (örneğin model henüz yoksa) kararı etkilemez, raporda not olarak listelenir.
- Severity değeri tanımsız olan bir test başarısız olursa güvenli tarafta kalınır ve `NO-GO` sayılır.
- Test hazırlığı hata verirse (örneğin veri dosyası yoksa) bu `error` olarak kaydedilir ve `NO-GO` sayılır.

> pytest'in çıkış kodu, karar KOŞULLU GO olsa bile başarısız test varsa `1` olur. CI'da nihai karar için `reports/gatekeeper/latest_report.json` → `decision` alanını okuyun.

---

## Kendi projenize uyarlama

### 1. Veriyi bağlayın
`configs/gatekeeper_rules.yaml` → `dataset.path` alanına Parquet dosyanızın yolunu yazın.

### 2. Veri kalitesi kuralı ekleyin (Great Expectations)
`expectation` alanına [GX expectation](https://greatexpectations.io/expectations/) adını snake_case olarak yazın. `kwargs` doğrudan expectation sınıfına geçirilir.

```yaml
data_quality:
  - name: email_format
    expectation: expect_column_values_to_match_regex
    kwargs: { column: email, regex: "^[^@]+@[^@]+\\.[^@]+$" }
    severity: KOŞULLU GO
```

### 3. İş kuralı ekleyin (Pandas)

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

### 4. Modeli bağlayın

Eğitilmiş modelinizi `models/selected_model.pkl` olarak kaydedin. Model, scikit-learn uyumlu olmalıdır (`predict`, sınıflandırma için `predict_proba`). Kategorik dönüşümleri içeren bir `Pipeline` önerilir; `train_sample_model.py` örnek olarak kullanılabilir.

```python
import pickle
with open("models/selected_model.pkl", "wb") as f:
    pickle.dump(model, f)
```

Model kontrolleri `model_gate.checks` altında tanımlanır:

| `type` | Ne kontrol eder | Örnek parametreler |
|---|---|---|
| `performance` | Test setinde metrik eşikleri | `min: {roc_auc: 0.7}`, `max: {brier: 0.2}` |
| `train_test_gap` | Overfitting: train'den test'e göreli düşüş | `metrics: [roc_auc]`, `max_relative_degradation: 0.15` |
| `feature_drift` | Train ile test arasında özellik dağılımı farkı (PSI) | `max_psi: 0.2` |
| `label_drift` | Hedef dağılımı farkı (PSI) | `max_psi: 0.1` |
| `segment_performance` | Her kategori segmentinde minimum başarı | `metric: roc_auc`, `min_value: 0.6`, `columns: [region]` |
| `leakage` | Tek başına hedefi aşırı iyi tahmin eden kolon | `max_single_feature_auc: 0.95` |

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

Train ve test verisi ayrı dosyalardaysa `model_gate.train_path` ve `model_gate.test_path` alanlarını doldurun. Boş bırakılırsa veri `test_size` ve `random_state` değerlerine göre bölünür.

Yeni bir kontrol tipi eklemek için `model_validator.py` içinde bir fonksiyon yazıp `@ModelValidator.register("tip_adi")` ile kaydedin. Fonksiyon `(başarılı_mı, mesaj, detaylar)` döndürmelidir.

> ⚠️ `pickle` dosyaları yüklenirken kod çalıştırabilir. Yalnızca güvendiğiniz kaynaktan gelen modelleri kullanın.

### 5. CI'a ekleyin (örnek: GitHub Actions)

```yaml
- run: pip install "git+https://github.com/<KULLANICI>/aiml-quality-framework.git"
- run: pytest gatekeeper/tests -v
- uses: actions/upload-artifact@v4
  if: always()
  with:
    name: gatekeeper-report
    path: reports/gatekeeper/
```

---

## Yol haritası

- [ ] Watcher: Evidently AI ile drift raporu ve alarm eşikleri
- [ ] Watcher: Teams / e-posta bildirimleri
- [ ] Gatekeeper: Model açıklanabilirlik (SHAP) ve kalibrasyon grafikleri
- [ ] Regresyon ve çok sınıflı modeller için örnek konfigürasyonlar

## Lisans

MIT
