"""Self-contained HTML data profile, in the same visual language as the Gatekeeper report.

One file, no external assets; light and dark themes follow the viewer's system
setting. Every chart has hover details, and every number is also in a table.
"""

from __future__ import annotations

import importlib.util
import math
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

import pandas as pd

from aiml_quality.profiling.stats import KINDS, Alert, ColumnProfile, DataProfile
from aiml_quality.profiling.suggest import Suggestion


def _gatekeeper_theme():
    """The Gatekeeper report module of the template, loaded by path: it only uses the standard library,
    while the template's 'shared' package expects to run inside a generated project."""
    path = Path(__file__).resolve().parent.parent / "template" / "shared" / "html_report.py"
    spec = importlib.util.spec_from_file_location("_aiml_quality_report_theme", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_theme = _gatekeeper_theme()
BASE_CSS, ICONS = _theme.CSS, _theme.ICONS

# ---------------------------------------------------------------- i18n
TEXT: dict[str, dict[str, str]] = {
    "en": {
        "eyebrow": "Data profile",
        "title": "Data profile",
        "generated": "Generated",
        "rows": "Rows", "columns": "Columns", "missing_cells": "Missing cells", "duplicate_rows": "Duplicate rows",
        "size": "Size", "file": "file", "memory": "in memory",
        "column_types": "Column types",
        "numeric": "Numeric", "categorical": "Categorical", "datetime": "Date / time", "boolean": "Boolean", "text": "Text",
        "needs_attention": "Needs attention", "no_alerts": "No issues found in this data.",
        "missing_title": "Missing values", "no_missing": "No column has missing values.",
        "suggested_title": "Suggested rules",
        "suggested_body": "{n} Gatekeeper rules were suggested from this data and written to {path}. "
        "They describe the data as it is today, including any errors it already has: review them before "
        "copying what you keep into configs/gatekeeper_rules.yaml.",
        "suggested_none": "Rule suggestions were not written for this run.",
        "columns_title": "Columns", "search": "Search columns…", "all": "All", "with_alerts": "With alerts",
        "no_match": "No columns match the filters.",
        "count": "Count", "missing": "Missing", "distinct": "Distinct", "min": "Min", "max": "Max", "mean": "Mean",
        "median": "Median", "std": "Std. dev.", "zeros": "Zeros", "negatives": "Negatives",
        "outliers": "Outliers (1.5 × IQR)", "future": "In the future", "top": "Most frequent",
        "length": "Length (min / mean / max)", "other": "Other ({n} values)", "rows_unit": "rows",
        "show_bins": "Show bins", "bin": "Bin", "value": "Value", "share": "Share",
        "sample_title": "Sample (first 10 rows)",
        "a_duplicates": "{n} duplicate rows ({ratio:.1%})",
        "a_high_missing": "{ratio:.1%} of the values are missing",
        "a_constant": "Only one value: {value}",
        "a_identifier": "Every value is unique: looks like an identifier",
        "a_almost_unique": "Almost every value is unique, but {duplicates} are duplicated: an identifier with duplicates?",
        "a_high_cardinality": "{distinct} distinct values: high cardinality",
        "a_rare_values": "Rare values (share < {share:.0%}): {values}",
        "a_skewed": "Strongly skewed distribution (skewness {skew:.1f})",
        "a_zeros": "{ratio:.1%} of the values are zero",
        "a_outliers": "{ratio:.1%} of the values are outliers (1.5 × IQR)",
        "a_future_dates": "{n} dates are in the future",
        "a_infinite": "{n:,} values are infinite (inf), often a division by zero; left out of the statistics",
        "l_duplicates": "Duplicates", "l_high_missing": "Missing", "l_constant": "Constant", "l_identifier": "Identifier",
        "l_almost_unique": "Duplicate IDs", "l_high_cardinality": "High cardinality", "l_rare_values": "Rare values",
        "l_skewed": "Skewed", "l_zeros": "Zeros", "l_outliers": "Outliers", "l_future_dates": "Future dates",
        "dataset": "Dataset",
        "id_unique": "Identifier column: every value is unique, so there is no distribution to show.",
        "id_duplicates": "Duplicated values",
    },
    "tr": {
        "eyebrow": "Veri profili",
        "title": "Veri profili",
        "generated": "Oluşturulma",
        "rows": "Satır", "columns": "Kolon", "missing_cells": "Eksik hücre", "duplicate_rows": "Tekrar eden satır",
        "size": "Boyut", "file": "dosya", "memory": "bellekte",
        "column_types": "Kolon tipleri",
        "numeric": "Sayısal", "categorical": "Kategorik", "datetime": "Tarih / saat", "boolean": "Mantıksal", "text": "Metin",
        "needs_attention": "İlgilenilmesi gerekenler", "no_alerts": "Bu veride bir sorun bulunmadı.",
        "missing_title": "Eksik değerler", "no_missing": "Hiçbir kolonda eksik değer yok.",
        "suggested_title": "Önerilen kurallar",
        "suggested_body": "Bu veriden {n} Gatekeeper kuralı önerildi ve {path} dosyasına yazıldı. "
        "Kurallar verinin bugünkü hâlini, içindeki olası hatalarla birlikte anlatır: tuttuklarınızı "
        "configs/gatekeeper_rules.yaml dosyasına kopyalamadan önce gözden geçirin.",
        "suggested_none": "Bu çalıştırmada kural önerisi yazılmadı.",
        "columns_title": "Kolonlar", "search": "Kolon ara…", "all": "Tümü", "with_alerts": "Uyarılı",
        "no_match": "Filtrelere uyan kolon yok.",
        "count": "Dolu", "missing": "Eksik", "distinct": "Farklı değer", "min": "En küçük", "max": "En büyük",
        "mean": "Ortalama", "median": "Medyan", "std": "Std. sapma", "zeros": "Sıfır", "negatives": "Negatif",
        "outliers": "Aykırı (1.5 × IQR)", "future": "Gelecekte", "top": "En sık",
        "length": "Uzunluk (min / ort. / maks)", "other": "Diğer ({n} değer)", "rows_unit": "satır",
        "show_bins": "Aralıkları göster", "bin": "Aralık", "value": "Değer", "share": "Pay",
        "sample_title": "Örnek (ilk 10 satır)",
        "a_duplicates": "{n} tekrar eden satır (%{pct:.1f})",
        "a_high_missing": "Eksik oranı: %{pct:.1f}",
        "a_constant": "Tek bir değer var: {value}",
        "a_identifier": "Her değer benzersiz: bir kimlik (ID) kolonu gibi görünüyor",
        "a_almost_unique": "Neredeyse her değer benzersiz ama {duplicates} tekrar var: tekrar eden ID'ler olabilir",
        "a_high_cardinality": "{distinct} farklı değer: yüksek kardinalite",
        "a_rare_values": "Seyrek değerler (pay < %{share_pct:.0f}): {values}",
        "a_skewed": "Çok çarpık dağılım (çarpıklık {skew:.1f})",
        "a_zeros": "Sıfır oranı: %{pct:.1f}",
        "a_outliers": "Aykırı değer oranı: %{pct:.1f} (1.5 × IQR)",
        "a_future_dates": "{n} tarih gelecekte",
        "a_infinite": "{n:,} değer sonsuz (inf), genellikle sıfıra bölmeden; istatistiklere katılmadı",
        "l_duplicates": "Tekrar", "l_high_missing": "Eksik", "l_constant": "Sabit", "l_identifier": "Kimlik",
        "l_almost_unique": "Tekrar eden ID", "l_high_cardinality": "Yüksek kardinalite", "l_rare_values": "Seyrek değer",
        "l_skewed": "Çarpık", "l_zeros": "Sıfırlar", "l_outliers": "Aykırı", "l_future_dates": "Gelecek tarih",
        "dataset": "Veri seti",
        "id_unique": "Kimlik kolonu: her değer benzersiz olduğu için gösterilecek bir dağılım yok.",
        "id_duplicates": "Tekrar eden değerler",
    },
}
# 'identifier' is information, not a problem
INFO_ALERTS = {"identifier"}

# Categorical slots for the column types (validated light on #fff and dark on #191919, adjacent CVD ΔE >= 11)
EXTRA_CSS = """
:root{--k-numeric:#257de0;--k-categorical:#f47230;--k-datetime:#00b894;--k-boolean:#f2a600;--k-text:#ee7fac;--series:#2563eb}
@media (prefers-color-scheme:dark){:root{--k-numeric:#338ced;--k-categorical:#e76624;--k-datetime:#00a888;--k-boolean:#d28e05;--k-text:#e24d8b;--series:#338ced}}
.tiles.five{grid-template-columns:repeat(5,1fr)}
.tile .t-sub{font-size:12.5px;color:var(--ink-3);margin-top:2px}
.types{padding:16px 18px;margin-bottom:12px}
.seg{display:flex;gap:2px;height:8px;border-radius:999px;overflow:hidden;background:var(--grid)}
.seg span{display:block;height:100%}
.chips-row{display:flex;flex-wrap:wrap;gap:6px}
.tag{display:inline-block;font-size:12px;font-weight:600;padding:2px 8px;border-radius:6px;background:var(--wash);color:var(--tone-ink);white-space:nowrap}
.kind{display:inline-flex;align-items:center;gap:6px;font-size:12.5px;color:var(--ink-2);white-space:nowrap}
.kind i{width:10px;height:10px;border-radius:50%;display:inline-block}
.panel{padding:16px 18px;margin-bottom:12px}
.issue .msg a{color:inherit;text-decoration:none}
.issue .msg a:hover{text-decoration:underline}
.note{color:var(--ink-3);font-size:13.5px;margin:0}
.panel p{margin:0;color:var(--ink-2)}
.panel code{font-size:13px;background:var(--surface-2);padding:1px 6px;border-radius:6px}
.hbars{display:grid;gap:4px}
.hbar{display:grid;grid-template-columns:minmax(90px,180px) 1fr minmax(110px,auto);align-items:center;gap:12px;font-size:13px;padding:3px 4px;border-radius:6px;outline:none}
.hbar:hover,.hbar:focus-visible{background:var(--surface-2)}
.hbar:focus-visible{box-shadow:inset 0 0 0 2px var(--accent)}
.hbar .lbl{color:var(--ink);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.hbar .track{display:block;height:14px}
.hbar .fill{display:block;height:100%;min-width:2px;border-radius:0 4px 4px 0;background:var(--series)}
.hbar.other .fill{background:var(--neutral)}
.hbars.share .track{background:var(--grid);border-radius:0 4px 4px 0}
.hbar .val{color:var(--ink-2);font-variant-numeric:tabular-nums;text-align:right;white-space:nowrap}
.colcard{padding:16px 18px;margin-bottom:12px;scroll-margin-top:12px}
.colhead{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:10px}
.colhead h3{margin:0;font-size:16px}
.colhead .dtype{font-size:12px;color:var(--ink-3);font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
.colnotes{margin:0 0 10px;padding:0;list-style:none;display:grid;gap:4px;font-size:13.5px}
.colnotes li{display:flex;gap:8px;align-items:flex-start;color:var(--ink-2)}
.colnotes svg{width:16px;height:16px;flex:none;margin-top:2px;color:var(--warning-ink)}
.colbody{display:grid;grid-template-columns:minmax(220px,300px) 1fr;gap:24px;align-items:start}
table.stats{font-size:13px}
table.stats td{padding:5px 8px}
table.stats td:first-child{color:var(--ink-3)}
table.stats td.num{color:var(--ink);text-align:right;display:table-cell}
.plot{position:relative;min-width:0}
svg.chart{display:block;width:100%;height:auto;fill:none;stroke:none;overflow:visible}
.chart .grid{stroke:var(--grid);stroke-width:1}
.chart .tick{fill:var(--ink-3);font-size:11px}
.chart .bar{fill:var(--series)}
.chart .hit{fill:transparent;cursor:pointer;outline:none}
.chart .hit:hover,.chart .hit:focus-visible{fill:var(--ink);fill-opacity:.06}
.chart .ref{stroke:var(--ink-3);stroke-width:1.5;stroke-dasharray:6 4}
.chart .ref-label{fill:var(--ink-2);font-size:11px}
.tip{position:absolute;z-index:2;pointer-events:none;background:var(--ink);color:var(--surface);font-size:12.5px;line-height:1.4;padding:6px 9px;border-radius:8px;white-space:nowrap;transform:translate(-50%,calc(-100% - 10px))}
details.bins{margin-top:6px;font-size:13px}
details.bins summary{cursor:pointer;color:var(--ink-2)}
details.bins td,details.bins th{padding:4px 10px}
.sample{overflow:auto}
.sample td,.sample th{white-space:nowrap;font-size:13px;padding:8px 12px}
.sample th{text-transform:none;letter-spacing:0;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
.colfilters{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:10px}
@media (max-width:720px){.tiles.five{grid-template-columns:repeat(2,1fr)}.colbody{grid-template-columns:1fr}
  .hbar{grid-template-columns:minmax(70px,120px) 1fr auto}}
"""

JS = """
(() => {
  document.querySelectorAll('.plot').forEach(plot => {
    const tip = plot.querySelector('.tip');
    if (!tip) return;
    const show = h => {
      const box = plot.getBoundingClientRect(), r = h.getBoundingClientRect();
      tip.textContent = h.dataset.tip;
      tip.style.left = Math.min(Math.max(r.left + r.width / 2 - box.left, 80), box.width - 80) + 'px';
      tip.style.top = (r.top - box.top) + 'px';
      tip.classList.remove('hidden');
    };
    plot.querySelectorAll('[data-tip]').forEach(h => {
      ['pointerenter', 'focus'].forEach(e => h.addEventListener(e, () => show(h)));
      ['pointerleave', 'blur'].forEach(e => h.addEventListener(e, () => tip.classList.add('hidden')));
    });
  });
  const cards = [...document.querySelectorAll('.colcard')];
  const chips = [...document.querySelectorAll('.colfilters .chip')];
  const search = document.getElementById('c-search');
  const empty = document.getElementById('c-empty');
  if (!search) return;                       // pages without column filters (model card)
  let filter = 'all';
  function apply() {
    const q = search.value.trim().toLowerCase();
    let shown = 0;
    cards.forEach(c => {
      const ok = (filter === 'all' || c.dataset.kind === filter || (filter === 'alerts' && c.dataset.alerts === '1'))
        && (!q || c.dataset.name.includes(q));
      c.classList.toggle('hidden', !ok);
      if (ok) shown++;
    });
    empty.classList.toggle('hidden', shown > 0);
  }
  chips.forEach(c => c.addEventListener('click', () => {
    chips.forEach(x => x.setAttribute('aria-pressed', String(x === c)));
    filter = c.dataset.filter; apply();
  }));
  search.addEventListener('input', apply);
})();
"""


# ---------------------------------------------------------------- formatting
def fmt(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        if math.isnan(value):
            return "—"
        if value.is_integer() and abs(value) < 1e15:
            return f"{int(value):,}"
        if abs(value) >= 1000:
            return f"{value:,.0f}"
        if abs(value) >= 1:
            return f"{value:,.2f}"
        return f"{value:.4g}"
    if isinstance(value, str) and len(value) >= 19 and value[4] == "-" and value[10] == "T":
        return value[:10] if value[11:19] == "00:00:00" else value[:16].replace("T", " ")
    return str(value)


def pct(n: int, total: int) -> str:
    return f"{n / total:.1%}" if total else "—"


def alert_text(alert: Alert, t) -> str:
    p = dict(alert.params)
    if "ratio" in p:
        p["pct"] = p["ratio"] * 100
    if "share" in p:
        p["share_pct"] = p["share"] * 100
    if "values" in p:
        p["values"] = ", ".join(fmt(v) for v in p["values"])
    if "value" in p:
        p["value"] = fmt(p["value"])
    return t(f"a_{alert.code}").format(**p)


# ---------------------------------------------------------------- charts
def _hbars(rows: list[tuple[str, int, bool]], total: int, t, label: str, share_scale: bool = False) -> str:
    """Ranked horizontal bars: (label, n, is_other). Values print at the end; hover repeats them.
    share_scale: bar length is n / total (a share of all rows) instead of n / the largest bar."""
    peak = (total if share_scale else max((n for _, n, _ in rows), default=0)) or 1
    items = []
    for name, n, other in rows:
        tip = f"{name}: {n:,} {t('rows_unit')} ({pct(n, total)})"
        items.append(
            f'<div class="hbar{" other" if other else ""}" tabindex="0" data-tip="{escape(tip)}">'
            f'<span class="lbl" title="{escape(name)}">{escape(name)}</span>'
            f'<span class="track"><span class="fill" style="width:{n / peak * 100:.2f}%"></span></span>'
            f'<span class="val">{n:,} · {pct(n, total)}</span></div>'
        )
    return (
        f'<div class="plot" role="img" aria-label="{escape(label)}"><div class="hbars{" share" if share_scale else ""}">{"".join(items)}</div>'
        f'<div class="tip hidden" role="status"></div></div>'
    )


def _bar_path(x: float, y: float, w: float, h: float, r: float = 4) -> str:
    """Column with a rounded top and a square base on the baseline."""
    r = min(r, w / 2, h)
    return (f"M{x:.1f},{y + h:.1f}V{y + r:.1f}Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f}"
            f"H{x + w - r:.1f}Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f}V{y + h:.1f}Z")


def _histogram(col: ColumnProfile, t) -> str:
    bins = col.histogram
    is_date = col.kind == "datetime"
    w, h, left, right, top, bottom = 560, 206, 44, 12, 30, 30
    pw, ph = w - left - right, h - top - bottom
    peak = max(b["n"] for b in bins) or 1
    slot = pw / len(bins)
    bw = max(slot - 2, 1)                     # 2px surface gap between neighbouring bars
    parts = []
    for frac in (0, 0.5, 1):
        y = top + ph - frac * ph
        parts.append(f'<line class="grid" x1="{left}" x2="{w - right}" y1="{y:.1f}" y2="{y:.1f}"/>')
        parts.append(f'<text class="tick" x="{left - 6}" y="{y + 4:.1f}" text-anchor="end">{fmt(round(peak * frac))}</text>')
    for i, b in enumerate(bins):
        x = left + i * slot + 1
        bh = b["n"] / peak * ph
        tip = f"{fmt(b['from'])} – {fmt(b['to'])}: {b['n']:,} {t('rows_unit')} ({pct(b['n'], col.count)})"
        if bh > 0:
            parts.append(f'<path class="bar" d="{_bar_path(x, top + ph - bh, bw, bh)}"/>')
        parts.append(
            f'<rect class="hit" x="{x - 1:.1f}" y="{top}" width="{slot:.1f}" height="{ph}" tabindex="0" '
            f'data-tip="{escape(tip)}"><title>{escape(tip)}</title></rect>'
        )
    lo, hi = bins[0]["from"], bins[-1]["to"]
    parts.append(f'<text class="tick" x="{left}" y="{h - 8}">{escape(fmt(lo))}</text>')
    parts.append(f'<text class="tick" x="{w - right}" y="{h - 8}" text-anchor="end">{escape(fmt(hi))}</text>')
    if not is_date and col.stats.get("median") is not None and hi != lo:
        med = col.stats["median"]
        x = left + (med - lo) / (hi - lo) * pw
        label = f"{t('median')} {fmt(med)}"
        anchor = "start" if x < left + pw * 0.75 else "end"
        dx = 5 if anchor == "start" else -5
        # the label sits above the plot, so tall bars never run into it
        parts.append(f'<line class="ref" x1="{x:.1f}" x2="{x:.1f}" y1="{top - 14}" y2="{top + ph}"/>')
        parts.append(f'<text class="ref-label" x="{x + dx:.1f}" y="{top - 8}" text-anchor="{anchor}">{escape(label)}</text>')
    label = f"{col.name}: {t(col.kind)}, {fmt(lo)} – {fmt(hi)}"
    rows = "".join(
        f'<tr><td>{escape(fmt(b["from"]))} – {escape(fmt(b["to"]))}</td><td class="num">{b["n"]:,}</td>'
        f'<td class="num">{pct(b["n"], col.count)}</td></tr>'
        for b in bins
    )
    return (
        f'<div class="plot"><svg class="chart" viewBox="0 0 {w} {h}" role="img" aria-label="{escape(label)}">'
        f'{"".join(parts)}</svg><div class="tip hidden" role="status"></div></div>'
        f'<details class="bins"><summary>{escape(t("show_bins"))}</summary><table><thead><tr>'
        f'<th>{escape(t("bin"))}</th><th style="text-align:right">{escape(t("count"))}</th>'
        f'<th style="text-align:right">{escape(t("share"))}</th></tr></thead><tbody>{rows}</tbody></table></details>'
    )


def _value_bars(col: ColumnProfile, t) -> str:
    rows = [(fmt(v["value"]), v["n"], False) for v in col.top_values]
    if col.other:
        rows.append((t("other").format(n=f"{col.distinct - len(col.top_values):,}"), col.other, True))
    return _hbars(rows, col.count, t, f"{col.name}: {t('top')}")


def _chart(col: ColumnProfile, t) -> str:
    if not col.count:
        return ""
    if col.looks_like_id:
        duplicated = [v for v in col.top_values if v["n"] > 1]
        if not duplicated:
            return f'<p class="note">{escape(t("id_unique"))}</p>'
        rows = [(fmt(v["value"]), v["n"], False) for v in duplicated]
        return (f'<div><p class="note" style="margin-bottom:6px">{escape(t("id_duplicates"))}</p>'
                f'{_hbars(rows, col.count, t, t("id_duplicates"))}</div>')
    few_numbers = col.kind == "numeric" and col.top_values and col.distinct <= 10
    if col.kind in ("numeric", "datetime") and col.histogram and not few_numbers:
        return _histogram(col, t)
    return _value_bars(col, t)


# ---------------------------------------------------------------- sections
def _stats_rows(col: ColumnProfile, t) -> list[tuple[str, str]]:
    rows = [
        (t("count"), f"{col.count:,}"),
        (t("missing"), f"{col.missing:,} ({pct(col.missing, col.rows)})"),
        (t("distinct"), f"{col.distinct:,} ({pct(col.distinct, col.count)})"),
    ]
    s = col.stats
    if col.kind == "numeric" and s:
        rows += [(t(k), fmt(s[k])) for k in ("min", "max", "mean", "median", "std")]
        rows += [(t("zeros"), f"{s['zeros']:,}"), (t("negatives"), f"{s['negatives']:,}"),
                 (t("outliers"), f"{s['outliers']:,} ({pct(s['outliers'], col.count)})")]
    elif col.kind == "datetime" and s:
        rows += [(t("min"), fmt(s["min"])), (t("max"), fmt(s["max"])), (t("future"), f"{s['future']:,}")]
    elif col.top_values and not col.looks_like_id:
        first = col.top_values[0]
        rows.append((t("top"), f"{fmt(first['value'])} ({pct(first['n'], col.count)})"))
        if col.kind == "text" and s:
            rows.append((t("length"), f"{s['min_length']} / {s['mean_length']:.0f} / {s['max_length']}"))
    return rows


def _column_card(col: ColumnProfile, t) -> str:
    problems = [a for a in col.alerts if a.code not in INFO_ALERTS]
    tags = "".join(
        f'<span class="tag tone-{"neutral" if a.code in INFO_ALERTS else "warning"}">{escape(t("l_" + a.code))}</span>'
        for a in col.alerts
    )
    notes = "".join(f'<li>{ICONS["alert"]}<span>{escape(alert_text(a, t))}</span></li>' for a in problems)
    stats = "".join(f'<tr><td>{escape(k)}</td><td class="num">{escape(v)}</td></tr>' for k, v in _stats_rows(col, t))
    return (
        f'<section class="card colcard" id="col-{escape(col.name)}" data-name="{escape(col.name.lower())}" '
        f'data-kind="{col.kind}" data-alerts="{1 if problems else 0}">'
        f'<div class="colhead"><h3>{escape(col.name)}</h3>'
        f'<span class="kind"><i style="background:var(--k-{col.kind})"></i>{escape(t(col.kind))}</span>'
        f'<span class="dtype">{escape(col.dtype)}</span>{tags}</div>'
        + (f'<ul class="colnotes">{notes}</ul>' if notes else "")
        + f'<div class="colbody"><table class="stats"><tbody>{stats}</tbody></table>{_chart(col, t)}</div></section>'
    )


def _size(n: int | None) -> str:
    if n is None:
        return "—"
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return str(n)


def _sample(df: pd.DataFrame) -> str:
    head = "".join(f"<th>{escape(str(c))}</th>" for c in df.columns)
    body = "".join(
        "<tr>" + "".join(
            f'<td>{escape(fmt(v.isoformat() if isinstance(v, pd.Timestamp) else v) if not pd.isna(v) else "—")[:60]}</td>'
            for v in row
        ) + "</tr>"
        for row in df.itertuples(index=False)
    )
    return f'<div class="card sample"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def render(profile: DataProfile, suggestions: list[Suggestion] | None, rules_path: str | None,
           language: str = "en", sample: bool = True) -> str:
    lang = language if language in TEXT else "en"

    def t(key: str) -> str:
        return TEXT[lang].get(key, key)

    total_cells = profile.rows * len(profile.columns)
    # ---------------------------------------------------------------- tiles
    tiles = [
        (t("rows"), f"{profile.rows:,}", ""),
        (t("columns"), f"{len(profile.columns):,}", ""),
        (t("missing_cells"), f"{profile.missing_cells:,}", pct(profile.missing_cells, total_cells)),
        (t("duplicate_rows"), f"{profile.duplicate_rows:,}", pct(profile.duplicate_rows, profile.rows)),
        (t("size"), _size(profile.file_bytes or profile.memory_bytes),
         f"{_size(profile.memory_bytes)} {t('memory')}" if profile.file_bytes else t("memory")),
    ]
    tiles_html = "".join(
        f'<div class="card tile"><div class="t-label">{escape(a)}</div><div class="t-value">{escape(b)}</div>'
        f'<div class="t-sub">{escape(c) or "&nbsp;"}</div></div>'
        for a, b, c in tiles
    )

    # ---------------------------------------------------------------- column types
    kinds = {k: n for k, n in profile.kind_counts().items() if n}
    n_cols = max(len(profile.columns), 1)
    seg = "".join(
        f'<span style="width:{n / n_cols * 100:.3f}%;background:var(--k-{k})" title="{escape(t(k))}: {n}"></span>'
        for k, n in kinds.items()
    )
    legend = "".join(
        f'<span><i style="background:var(--k-{k})"></i>{escape(t(k))} · {n}</span>' for k, n in kinds.items()
    )
    types_html = (
        f'<div class="card types" role="img" aria-label="{escape(t("column_types"))}: '
        + ", ".join(f"{t(k)} {n}" for k, n in kinds.items())
        + f'"><div class="seg">{seg}</div><div class="legend">{legend}</div></div>'
    )

    # ---------------------------------------------------------------- alerts
    problems = [a for a in profile.all_alerts() if a.code not in INFO_ALERTS]
    if problems:
        items = "".join(
            f'<div class="card issue tone-warning"><span class="ico">{ICONS["alert"]}</span><div>'
            f'<b>{escape(a.column or t("dataset"))} <span class="tag tone-warning">{escape(t("l_" + a.code))}</span></b>'
            + (f'<div class="msg"><a href="#col-{escape(a.column)}">{escape(alert_text(a, t))}</a></div>' if a.column
               else f'<div class="msg">{escape(alert_text(a, t))}</div>')
            + "</div></div>"
            for a in problems
        )
        alerts_html = f'<div class="issues">{items}</div>'
    else:
        alerts_html = (f'<div class="card issue tone-good"><span class="ico">{ICONS["check"]}</span>'
                       f'<div><div class="msg">{escape(t("no_alerts"))}</div></div></div>')

    # ---------------------------------------------------------------- missing values
    with_missing = sorted((c for c in profile.columns if c.missing), key=lambda c: -c.missing)
    missing_html = (
        f'<div class="card panel">{_hbars([(c.name, c.missing, False) for c in with_missing], profile.rows, t, t("missing_title"), share_scale=True)}</div>'
        if with_missing else f'<div class="card panel"><p>{escape(t("no_missing"))}</p></div>'
    )

    # ---------------------------------------------------------------- suggested rules
    if suggestions is not None and rules_path:
        body = escape(t("suggested_body")).replace("{n}", str(len(suggestions))).replace(
            "{path}", f"<code>{escape(rules_path)}</code>")
    else:
        body = escape(t("suggested_none"))
    suggested_html = f'<div class="card panel"><p>{body}</p></div>'

    # ---------------------------------------------------------------- columns
    counts = {"all": len(profile.columns), **kinds,
              "alerts": sum(any(a.code not in INFO_ALERTS for a in c.alerts) for c in profile.columns)}
    chips = "".join(
        f'<button class="chip" type="button" data-filter="{k}" aria-pressed="{str(k == "all").lower()}">'
        f'{escape(t("with_alerts") if k == "alerts" else t(k))}<span class="n">{n}</span></button>'
        for k, n in counts.items() if n or k in ("all",)
    )
    cards = "".join(_column_card(c, t) for c in profile.columns)

    name = profile.source.replace("\\", "/").rsplit("/", 1)[-1] or t("dataset")
    generated = datetime.now().strftime("%Y-%m-%d %H:%M")
    return f"""<!DOCTYPE html>
<html lang="{lang}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(t("title"))} · {escape(name)}</title>
<style>{BASE_CSS}{EXTRA_CSS}</style>
</head>
<body>
<div class="wrap">
  <header class="top">
    <div><div class="eyebrow"><span lang="en">AI / ML Quality Gate</span> · {escape(t("eyebrow"))}</div><h1>{escape(t("title"))} — {escape(name)}</h1></div>
    <div class="meta">{escape(t("generated"))}: {generated}<br>{escape(profile.source)}</div>
  </header>

  <div class="tiles five">{tiles_html}</div>
  <h2>{escape(t("column_types"))}</h2>
  {types_html}
  <h2>{escape(t("needs_attention"))}</h2>
  {alerts_html}
  <h2>{escape(t("missing_title"))}</h2>
  {missing_html}
  <h2>{escape(t("suggested_title"))}</h2>
  {suggested_html}

  <h2>{escape(t("columns_title"))}</h2>
  <div class="colfilters" role="group">{chips}
    <input id="c-search" type="search" placeholder="{escape(t("search"))}" aria-label="{escape(t("search"))}"></div>
  {cards}
  <div id="c-empty" class="card empty hidden">{escape(t("no_match"))}</div>

  {f'<h2>{escape(t("sample_title"))}</h2>{_sample(profile.sample)}' if sample else ""}

  <footer>aiml-quality-framework · <a href="https://github.com/hzrylmz/aiml-quality-framework">github.com/hzrylmz/aiml-quality-framework</a></footer>
</div>
<script>{JS}</script>
</body>
</html>
"""


__all__ = ["render", "TEXT", "KINDS"]
