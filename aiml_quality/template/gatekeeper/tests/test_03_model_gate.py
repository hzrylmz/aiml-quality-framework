"""Model kalite kapısı (scikit-learn).

models/selected_model.pkl yoksa bu dosyadaki tüm testler otomatik SKIPPED olur
ve karar motoru bunları sadece not olarak raporlar. Model eklendiğinde
configs/gatekeeper_rules.yaml -> model_gate.checks altındaki kontroller
(performans, overfitting, drift, segment, sızıntı) aktifleşir.

Örnek model üretmek için: python train_sample_model.py
"""

import pytest

from gatekeeper.rules import load_rules
from gatekeeper.validators import ModelValidator

STAGE = "model_gate"
MODEL_CFG = load_rules()["model_gate"]

pytestmark = pytest.mark.skipif(
    not ModelValidator.model_exists(MODEL_CFG),
    reason=f"{MODEL_CFG['model_path']} bulunamadı - model eklendiğinde model testleri aktifleşir",
)


def _check_params():
    return [
        pytest.param(c, id=c["name"], marks=pytest.mark.severity(c.get("severity", "NO-GO")))
        for c in MODEL_CFG.get("checks") or []
    ]


@pytest.mark.severity("NO-GO")
def test_model_loads_and_predicts(model_validator, dataset, record_property):
    """Model yüklenebilmeli ve veri şemasıyla tahmin üretebilmeli (smoke test)."""
    model = model_validator.model
    assert hasattr(model, "predict"), "Model nesnesinde predict() yok"
    features = model_validator.prepare(dataset).drop(columns=[model_validator.label]).head(20)
    preds = model.predict(features)
    record_property("message", f"{len(preds)} örnek için tahmin üretildi")
    assert len(preds) == len(features)


@pytest.mark.parametrize("check_cfg", _check_params())
def test_model_check(check_cfg, model_validator, record_property):
    result = model_validator.validate_check(check_cfg)
    record_property("message", result.message)
    record_property("details", result.details)
    assert result.success, result.failure_message()

