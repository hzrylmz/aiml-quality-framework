# AI/ML Kalite Kapısı Projesi

Bu proje `aiml-quality init` ile oluşturuldu.

## Hızlı başlangıç

```bash
python create_sample_data.py          # örnek veri (data/processed_data.parquet)
pytest gatekeeper/tests -v            # kalite kapısı -> reports/gatekeeper/latest_report.md
python train_sample_model.py          # (opsiyonel) örnek model -> model testleri aktifleşir
python -m watcher.run_monitoring      # izleme hattı (placeholder)
```

## Kendi projenize uyarlama

1. Kendi verinizi `data/processed_data.parquet` olarak koyun (veya `configs/gatekeeper_rules.yaml` → `dataset.path`).
2. `configs/gatekeeper_rules.yaml` içindeki kolon adlarını ve eşikleri kendi verinize göre düzenleyin.
3. Eğitilmiş modelinizi `models/selected_model.pkl` olarak kaydedin (scikit-learn uyumlu: `predict` / `predict_proba`).
4. `pytest gatekeeper/tests -v` → karar: **GO / KOŞULLU GO / NO-GO**.

| Klasör | Görev |
|---|---|
| `configs/` | Tüm kurallar ve eşikler (koddan bağımsız) |
| `shared/` | Veri okuma, YAML okuma, karar motoru |
| `gatekeeper/validators/` | GX, Pandas ve scikit-learn sarmalayıcıları |
| `gatekeeper/tests/` | Kuralları çalıştıran pytest testleri |
| `watcher/` | Canlı sonrası drift izleme (Evidently için iskelet; `pip install evidently`) |
| `reports/` | Üretilen karar raporları |
