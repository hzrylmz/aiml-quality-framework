"""Model card: what a pickled scikit-learn model is, expects and relies on.

SECURITY: loading a pickle can execute code. Only use it on models you trust.
"""

from __future__ import annotations

import hashlib
import inspect
import pickle
import sys
from dataclasses import dataclass, field
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

import numpy as np

MODEL_SUFFIXES = (".pkl", ".pickle", ".joblib")
TOP_IMPORTANCES = 15


@dataclass
class Step:
    name: str
    cls: str
    changed: dict[str, Any]        # parameters that differ from the class defaults


@dataclass
class ModelCard:
    path: str
    file_bytes: int
    sha256: str
    modified: str
    estimator: str
    task: str                       # binary | multiclass | regression | unknown
    steps: list[Step]
    inputs: list[str]
    categorical_inputs: list[str]
    classes: list[Any]
    importances: list[tuple[str, float]]
    importance_kind: str            # feature_importances_ | coef_ | ""
    trained_with: str | None        # scikit-learn version stored in the pickle
    installed: str | None
    notes: list[str] = field(default_factory=list)


def load_model(path: Path):
    sys.path.insert(0, str(Path.cwd()))    # custom classes of the project can be unpickled
    try:
        if path.suffix.lower() == ".joblib":
            import joblib

            return joblib.load(path)
        with path.open("rb") as f:
            return pickle.load(f)  # noqa: S301 - the user points at a model they trust
    finally:
        sys.path.pop(0)


def _changed_params(est) -> dict[str, Any]:
    try:
        params = est.get_params(deep=False)
        defaults = {
            k: p.default for k, p in inspect.signature(type(est).__init__).parameters.items()
            if p.default is not inspect.Parameter.empty
        }
    except (TypeError, ValueError, AttributeError):
        return {}
    changed = {}
    for key, value in params.items():
        if hasattr(value, "get_params") or isinstance(value, (list, tuple)) and value and hasattr(value[0], "__len__"):
            continue                  # nested estimators / transformer lists are shown as steps
        if key not in defaults or repr(defaults[key]) != repr(value):
            changed[key] = value
    return changed


def _steps(model) -> list[Step]:
    steps = []
    items = model.steps if hasattr(model, "steps") else [(type(model).__name__, model)]
    for name, est in items:
        if est in (None, "passthrough"):
            continue
        steps.append(Step(name, type(est).__name__, _changed_params(est)))
        for sub_name, sub, cols in getattr(est, "transformers", None) or []:
            if sub in ("drop", "passthrough") or sub is None:
                continue
            inner = sub.steps if hasattr(sub, "steps") else [(sub_name, sub)]
            for inner_name, inner_est in inner:
                label = f"{name} › {sub_name}" + (f" › {inner_name}" if inner_name != sub_name else "")
                steps.append(Step(f"{label}  [{', '.join(map(str, cols)) if isinstance(cols, list) else cols}]",
                                  type(inner_est).__name__, _changed_params(inner_est)))
    return steps


def _final(model):
    return model.steps[-1][1] if hasattr(model, "steps") else model


def _categorical_inputs(model) -> list[str]:
    from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

    found = []
    for _, est in getattr(model, "steps", []):
        for _, sub, cols in getattr(est, "transformers_", None) or getattr(est, "transformers", None) or []:
            encoders = [s for _, s in sub.steps] if hasattr(sub, "steps") else [sub]
            if any(isinstance(e, (OneHotEncoder, OrdinalEncoder)) for e in encoders) and isinstance(cols, list):
                found += [str(c) for c in cols]
    return found


def _importances(model) -> tuple[list[tuple[str, float]], str]:
    final = _final(model)
    if hasattr(final, "feature_importances_"):
        values, kind = np.asarray(final.feature_importances_, dtype=float), "feature_importances_"
    elif hasattr(final, "coef_"):
        coef = np.asarray(final.coef_, dtype=float)
        values, kind = (np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)), "coef_"
    else:
        return [], ""
    names = None
    if hasattr(model, "steps") and len(model.steps) > 1:
        try:
            names = list(model[:-1].get_feature_names_out())
        except Exception:  # noqa: BLE001 - not every transformer can name its outputs
            names = None
    if names is None or len(names) != len(values):
        names = [str(n) for n in getattr(final, "feature_names_in_", [])] or [f"feature {i}" for i in range(len(values))]
    total = values.sum() or 1.0
    ranked = sorted(zip(names, values / total), key=lambda x: -x[1])
    return [(str(n).replace("__", " › ", 1), float(v)) for n, v in ranked[:TOP_IMPORTANCES]], kind


def _task(model) -> str:
    classes = getattr(model, "classes_", None)
    if classes is not None:
        return "binary" if len(classes) == 2 else "multiclass"
    try:
        from sklearn.base import is_regressor

        if is_regressor(model):
            return "regression"
    except ImportError:
        pass
    return "unknown"


def inspect_model(path: str | Path) -> ModelCard:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    raw = path.read_bytes()
    model = load_model(path)
    if not hasattr(model, "predict"):
        raise ValueError(f"{path} does not hold a model with predict(): {type(model).__name__}")
    try:
        import sklearn

        installed = sklearn.__version__
    except ImportError:
        installed = None
    try:
        trained_with = model.__getstate__().get("_sklearn_version")   # scikit-learn stores it in the pickle
    except Exception:  # noqa: BLE001 - not a scikit-learn estimator
        trained_with = None
    importances, kind = _importances(model)
    card = ModelCard(
        path=str(path), file_bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
        modified=datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
        estimator=type(_final(model)).__name__, task=_task(model), steps=_steps(model),
        inputs=[str(c) for c in getattr(model, "feature_names_in_", [])],
        categorical_inputs=_categorical_inputs(model),
        classes=[c.item() if hasattr(c, "item") else c for c in getattr(model, "classes_", [])],
        importances=importances, importance_kind=kind, trained_with=trained_with, installed=installed,
    )
    if trained_with and installed and trained_with != installed:
        card.notes.append("version_mismatch")
    if not card.inputs:
        card.notes.append("no_input_names")
    return card


def suggested_model_gate(card: ModelCard) -> str:
    lines = ["model_gate:", f"  model_path: {card.path}"]
    if card.task in ("binary", "multiclass", "regression"):
        lines.append(f"  task_type: {card.task}")
    lines.append(f"  cat_features: [{', '.join(card.categorical_inputs)}]")
    lines.append("  label: <your target column>")
    return "\n".join(lines)


# ---------------------------------------------------------------- HTML
TEXT = {
    "en": {
        "eyebrow": "Model card", "title": "Model card", "generated": "Generated",
        "estimator": "Model", "task": "Task", "inputs": "Input columns", "size": "File size",
        "binary": "Binary classification", "multiclass": "Multiclass classification",
        "regression": "Regression", "unknown": "Unknown",
        "security": "This file was loaded with pickle, which can execute code: only inspect models you trust.",
        "version_mismatch": "Trained with scikit-learn {trained}, but {installed} is installed: predictions may differ "
        "or loading may fail. Retrain or pin the version.",
        "no_input_names": "The model does not record its input column names (it was trained on a NumPy array): "
        "the Gatekeeper cannot check that the data has the right columns.",
        "pipeline": "Pipeline", "step": "Step", "class": "Class", "params": "Parameters set (non-default)",
        "defaults": "defaults", "expected": "Expected input columns", "categorical": "categorical",
        "classes": "Classes", "importance": "What the model relies on",
        "importance_note_feature_importances_": "Built-in feature importance of the model (impurity based): "
        "a quick view, not a causal explanation.",
        "importance_note_coef_": "Absolute coefficients of the model, normalised to sum to 1. They are comparable "
        "only if the inputs were scaled.",
        "no_importance": "This model type does not expose feature importances.",
        "suggested": "Suggested model_gate settings", "suggested_note": "Copy into configs/gatekeeper_rules.yaml and "
        "set label to your target column.",
        "file": "File", "sha256": "SHA-256", "modified": "Modified", "trained_with": "Trained with scikit-learn",
        "installed": "Installed scikit-learn", "rows_unit": "share",
    },
    "tr": {
        "eyebrow": "Model kartı", "title": "Model kartı", "generated": "Oluşturulma",
        "estimator": "Model", "task": "Görev", "inputs": "Girdi kolonları", "size": "Dosya boyutu",
        "binary": "İkili sınıflandırma", "multiclass": "Çok sınıflı sınıflandırma",
        "regression": "Regresyon", "unknown": "Bilinmiyor",
        "security": "Bu dosya pickle ile yüklendi ve pickle kod çalıştırabilir: yalnızca güvendiğiniz modelleri inceleyin.",
        "version_mismatch": "Model scikit-learn {trained} ile eğitilmiş ama kurulu sürüm {installed}: tahminler "
        "farklılaşabilir ya da yükleme başarısız olabilir. Modeli yeniden eğitin veya sürümü sabitleyin.",
        "no_input_names": "Model girdi kolon adlarını saklamıyor (NumPy dizisiyle eğitilmiş): Gatekeeper verinin "
        "doğru kolonlara sahip olduğunu kontrol edemez.",
        "pipeline": "Pipeline", "step": "Adım", "class": "Sınıf", "params": "Ayarlanan parametreler (varsayılan dışı)",
        "defaults": "varsayılanlar", "expected": "Beklenen girdi kolonları", "categorical": "kategorik",
        "classes": "Sınıflar", "importance": "Model neye dayanıyor",
        "importance_note_feature_importances_": "Modelin kendi özellik önemi (impurity tabanlı): hızlı bir bakış, "
        "nedensel bir açıklama değildir.",
        "importance_note_coef_": "Modelin mutlak katsayıları, toplamı 1 olacak şekilde normalize edildi. Yalnızca "
        "girdiler ölçeklendiyse karşılaştırılabilir.",
        "no_importance": "Bu model tipi özellik önemi sunmuyor.",
        "suggested": "Önerilen model_gate ayarları", "suggested_note": "configs/gatekeeper_rules.yaml dosyasına "
        "kopyalayın ve label alanına hedef kolonunuzu yazın.",
        "file": "Dosya", "sha256": "SHA-256", "modified": "Değiştirilme", "trained_with": "Eğitildiği scikit-learn",
        "installed": "Kurulu scikit-learn", "rows_unit": "pay",
    },
}


def render_model_card(card: ModelCard, language: str = "en") -> str:
    from aiml_quality.profiling.report import BASE_CSS, EXTRA_CSS, ICONS, JS, _size, fmt

    lang = language if language in TEXT else "en"

    def t(key: str) -> str:
        return TEXT[lang].get(key, key)

    name = Path(card.path).name
    tiles = [
        (t("estimator"), card.estimator), (t("task"), t(card.task)),
        (t("inputs"), f"{len(card.inputs):,}" if card.inputs else "—"), (t("size"), _size(card.file_bytes)),
    ]
    tiles_html = "".join(
        f'<div class="card tile"><div class="t-label">{escape(a)}</div><div class="t-value" style="font-size:22px">'
        f"{escape(b)}</div></div>" for a, b in tiles
    )
    notes = [(t("security"), "neutral")]
    if "version_mismatch" in card.notes:
        notes.append((t("version_mismatch").format(trained=card.trained_with, installed=card.installed), "warning"))
    if "no_input_names" in card.notes:
        notes.append((t("no_input_names"), "warning"))
    notes_html = "".join(
        f'<div class="card issue tone-{tone}"><span class="ico">{ICONS["alert"]}</span><div>'
        f'<div class="msg">{escape(text)}</div></div></div>' for text, tone in notes
    )

    rows = "".join(
        f"<tr><td>{escape(s.name)}</td><td><code>{escape(s.cls)}</code></td><td>"
        + (escape(", ".join(f"{k}={v!r}" for k, v in s.changed.items())) or f'<span class="note">{escape(t("defaults"))}</span>')
        + "</td></tr>"
        for s in card.steps
    )
    pipeline_html = (
        f'<div class="card" style="overflow:auto"><table><thead><tr><th>{escape(t("step"))}</th>'
        f'<th>{escape(t("class"))}</th><th>{escape(t("params"))}</th></tr></thead><tbody>{rows}</tbody></table></div>'
    )

    cats = set(card.categorical_inputs)
    inputs_html = (
        '<div class="card panel"><div class="chips-row">' + "".join(
            f'<span class="tag tone-neutral">{escape(c)}'
            + (f' · {escape(t("categorical"))}' if c in cats else "") + "</span>" for c in card.inputs
        ) + "</div></div>"
    ) if card.inputs else ""
    classes_html = (
        '<div class="card panel"><div class="chips-row">'
        + "".join(f'<span class="tag tone-neutral">{escape(fmt(c))}</span>' for c in card.classes) + "</div></div>"
    ) if card.classes else ""

    if card.importances:
        peak = card.importances[0][1] or 1
        bars = "".join(
            f'<div class="hbar" tabindex="0" data-tip="{escape(n)}: {v:.1%}"><span class="lbl" title="{escape(n)}">'
            f'{escape(n)}</span><span class="track"><span class="fill" style="width:{v / peak * 100:.2f}%"></span></span>'
            f'<span class="val">{v:.1%}</span></div>' for n, v in card.importances
        )
        importance_html = (
            f'<div class="card panel"><p class="note" style="margin-bottom:10px">'
            f'{escape(t("importance_note_" + card.importance_kind))}</p>'
            f'<div class="plot" role="img" aria-label="{escape(t("importance"))}"><div class="hbars">{bars}</div>'
            f'<div class="tip hidden" role="status"></div></div></div>'
        )
    else:
        importance_html = f'<div class="card panel"><p>{escape(t("no_importance"))}</p></div>'

    file_rows = "".join(
        f'<tr><td>{escape(k)}</td><td class="num" style="font-family:ui-monospace,Menlo,monospace">{escape(v)}</td></tr>'
        for k, v in [(t("file"), card.path), (t("sha256"), card.sha256), (t("modified"), card.modified.replace("T", " ")),
                     (t("trained_with"), card.trained_with or "—"), (t("installed"), card.installed or "—")]
    )
    snippet = escape(suggested_model_gate(card))
    generated = datetime.now().strftime("%Y-%m-%d %H:%M")
    return f"""<!DOCTYPE html>
<html lang="{lang}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(t("title"))} · {escape(name)}</title>
<style>{BASE_CSS}{EXTRA_CSS}
.tiles.four{{grid-template-columns:repeat(4,1fr)}}
pre.snippet{{margin:8px 0 0;padding:12px;background:var(--surface-2);border:1px solid var(--hair);border-radius:8px;font-size:13px;overflow:auto}}
table.file td.num{{text-align:left;word-break:break-all;white-space:normal}}
</style>
</head>
<body>
<div class="wrap">
  <header class="top">
    <div><div class="eyebrow"><span lang="en">AI / ML Quality Gate</span> · {escape(t("eyebrow"))}</div>
    <h1>{escape(t("title"))} — {escape(name)}</h1></div>
    <div class="meta">{escape(t("generated"))}: {generated}<br>{escape(card.path)}</div>
  </header>
  <div class="tiles four">{tiles_html}</div>
  <div class="issues">{notes_html}</div>
  <h2>{escape(t("importance"))}</h2>
  {importance_html}
  <h2>{escape(t("expected"))}</h2>
  {inputs_html or '<div class="card panel"><p>—</p></div>'}
  {f'<h2>{escape(t("classes"))}</h2>{classes_html}' if classes_html else ""}
  <h2>{escape(t("pipeline"))}</h2>
  {pipeline_html}
  <h2>{escape(t("suggested"))}</h2>
  <div class="card panel"><p class="note">{escape(t("suggested_note"))}</p><pre class="snippet">{snippet}</pre></div>
  <h2>{escape(t("file"))}</h2>
  <div class="card"><table class="stats file"><tbody>{file_rows}</tbody></table></div>
  <footer>aiml-quality-framework · <a href="https://github.com/hzrylmz/aiml-quality-framework">github.com/hzrylmz/aiml-quality-framework</a></footer>
</div>
<script>{JS}</script>
</body>
</html>
"""
