"""Self-contained HTML decision report.

One file, no external assets (CSS and JS are inline), so it opens offline and
works as a CI artifact. Rendered server-side; JavaScript only adds filtering.
Light and dark themes follow the viewer's system setting.

Status colors (good / warning / critical) always come with an icon and a text
label, so meaning never depends on color alone.
"""

from __future__ import annotations

import json
from html import escape
from typing import Any, Callable

ICONS = {
    # decision / outcome -> inline SVG (stroke = currentColor)
    "check": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>',
    "alert": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 7v6"/><path d="M12 17h.01"/></svg>',
    "cross": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 7l10 10M17 7L7 17"/></svg>',
    "skip": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 12h8"/></svg>',
}
DECISION_STYLE = {"GO": ("good", "check"), "CONDITIONAL GO": ("warning", "alert"), "NO-GO": ("critical", "cross")}
OUTCOME_STYLE = {
    "passed": ("good", "check"),
    "failed": ("critical", "cross"),
    "error": ("critical", "cross"),
    "skipped": ("neutral", "skip"),
}

CSS = """
:root{
  --page:#f4f5f7;--surface:#ffffff;--surface-2:#f8f9fb;--ink:#0b0b0b;--ink-2:#4a4f57;--ink-3:#6b717b;
  --hair:rgba(11,11,11,.10);--grid:#e7e7e7;
  --good:#0aac23;--good-ink:#006c10;--good-wash:#e9f7ec;
  --warning:#fbb315;--warning-ink:#7a5200;--warning-wash:#fff6e0;
  --critical:#dc3c3d;--critical-ink:#a3191a;--critical-wash:#fdecec;
  --neutral:#8a8f98;--neutral-ink:#4a4f57;--neutral-wash:#eef0f3;
  --accent:#2563eb;--series:#2563eb;
}
@media (prefers-color-scheme:dark){:root{
  --page:#111111;--surface:#191919;--surface-2:#202020;--ink:#f2f2f2;--ink-2:#c2c6cc;--ink-3:#9aa0a8;
  --hair:rgba(255,255,255,.10);--grid:#303030;
  --good-ink:#53c556;--good-wash:#0f2a14;
  --warning-ink:#fbb315;--warning-wash:#2e2510;
  --critical-ink:#f07172;--critical-wash:#311516;
  --neutral:#7d838c;--neutral-ink:#c2c6cc;--neutral-wash:#26282b;
  --accent:#60a5fa;--series:#338ced;
}}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
.wrap{max-width:1080px;margin:0 auto;padding:32px 24px 56px}
header.top{display:flex;justify-content:space-between;align-items:flex-end;gap:16px;flex-wrap:wrap;margin-bottom:20px}
.eyebrow{font-size:12px;font-weight:600;letter-spacing:.12em;text-transform:uppercase;color:var(--accent)}
h1{margin:4px 0 0;font-size:26px;font-weight:700}
.meta{color:var(--ink-3);font-size:13px;text-align:right}
.card{background:var(--surface);border:1px solid var(--hair);border-radius:14px}
.hero{display:flex;align-items:center;gap:20px;padding:24px 28px;margin-bottom:16px;border-left:6px solid var(--tone)}
.hero .badge{flex:none;width:64px;height:64px;border-radius:50%;display:grid;place-items:center;background:var(--wash);color:var(--tone-ink)}
.hero .badge svg{width:36px;height:36px;fill:none;stroke:currentColor;stroke-width:2.6;stroke-linecap:round;stroke-linejoin:round}
.hero .label{font-size:13px;color:var(--ink-3);font-weight:600;text-transform:uppercase;letter-spacing:.08em}
.hero .value{font-size:48px;font-weight:700;line-height:1.05;color:var(--tone-ink)}
.hero .sub{color:var(--ink-2);margin-top:4px}
.partial{display:inline-block;margin-left:10px;vertical-align:middle;font-size:13px;font-weight:700;letter-spacing:.06em;padding:3px 10px;border-radius:6px;background:var(--warning-wash);color:var(--warning-ink)}
.tone-good{--tone:var(--good);--tone-ink:var(--good-ink);--wash:var(--good-wash)}
.tone-warning{--tone:var(--warning);--tone-ink:var(--warning-ink);--wash:var(--warning-wash)}
.tone-critical{--tone:var(--critical);--tone-ink:var(--critical-ink);--wash:var(--critical-wash)}
.tone-neutral{--tone:var(--neutral);--tone-ink:var(--neutral-ink);--wash:var(--neutral-wash)}
.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:12px}
.tile{padding:16px 18px}
.tile .t-label{font-size:13px;color:var(--ink-3)}
.tile .t-value{font-size:30px;font-weight:600;margin-top:2px}
.dist{padding:16px 18px;margin-bottom:16px}
.bar{display:flex;gap:2px;height:8px;border-radius:999px;overflow:hidden;background:var(--grid)}
.bar span{display:block;height:100%}
.legend{display:flex;gap:18px;flex-wrap:wrap;margin-top:10px;font-size:13px;color:var(--ink-2)}
.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px;vertical-align:-1px}
h2{font-size:17px;margin:28px 0 10px}
.history{display:flex;gap:8px;flex-wrap:wrap;padding:14px 16px}
.run,.st{display:flex;align-items:center;gap:8px;padding:6px 12px 6px 8px;border-radius:999px;background:var(--wash);color:var(--tone-ink);font-size:13px;font-weight:600;white-space:nowrap}
.run svg,.st svg{width:16px;height:16px;flex:none}
.run small,.st small{font-weight:400;color:var(--ink-3)}
.run.current{outline:2px solid var(--tone);outline-offset:1px}
.issues{display:grid;gap:8px}
.issue{display:flex;gap:12px;padding:12px 16px;border-left:4px solid var(--tone)}
.issue .ico{flex:none;color:var(--tone-ink);width:20px;height:20px;margin-top:2px}
.issue b{display:block}
.issue .msg{color:var(--ink-2);font-size:14px;word-break:break-word}
svg{fill:none;stroke:currentColor;stroke-width:2.4;stroke-linecap:round;stroke-linejoin:round}
.filters{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:10px}
.chip{border:1px solid var(--hair);background:var(--surface);color:var(--ink-2);border-radius:999px;padding:6px 12px;font:inherit;font-size:13px;cursor:pointer}
.chip[aria-pressed="true"]{background:var(--ink);color:var(--surface);border-color:var(--ink)}
.chip .n{opacity:.7;margin-left:4px}
select,input[type=search]{font:inherit;font-size:13px;color:var(--ink);background:var(--surface);border:1px solid var(--hair);border-radius:8px;padding:6px 10px}
input[type=search]{margin-left:auto;min-width:200px}
table{width:100%;border-collapse:collapse;font-size:14px}
th{text-align:left;font-size:12px;font-weight:600;color:var(--ink-3);text-transform:uppercase;letter-spacing:.06em;padding:10px 14px;border-bottom:1px solid var(--grid)}
td{padding:10px 14px;border-bottom:1px solid var(--grid);vertical-align:top}
tr.stage td{background:var(--surface-2);font-weight:600;font-size:13px;color:var(--ink-2)}
tr.row{cursor:pointer}
tr.row:hover td{background:var(--surface-2)}
tr.row:focus-visible{outline:2px solid var(--accent);outline-offset:-2px}
td.num{text-align:right;font-variant-numeric:tabular-nums;color:var(--ink-3);white-space:nowrap}
td.msg{color:var(--ink-2);word-break:break-word}
.status{display:inline-flex;align-items:center;gap:6px;font-weight:600;color:var(--tone-ink);white-space:nowrap}
.status svg{width:16px;height:16px}
.sev{display:inline-block;font-size:12px;font-weight:600;padding:2px 8px;border-radius:6px;white-space:nowrap;background:var(--wash);color:var(--tone-ink)}
tr.detail td{background:var(--surface-2);padding:0 14px 14px}
tr.detail pre{margin:0;padding:12px;background:var(--surface);border:1px solid var(--hair);border-radius:8px;font-size:12.5px;overflow:auto;max-height:340px}
.cal{padding:16px 18px;margin-bottom:12px}
.cal-head{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:4px}
.cal-head .ece{color:var(--ink-2);font-size:14px;font-variant-numeric:tabular-nums}
.cal-note{color:var(--ink-3);font-size:13px;margin:0 0 8px}
.cal-body{display:grid;grid-template-columns:minmax(0,440px) 1fr;gap:28px;align-items:start}
.cal-plot{position:relative}
svg.chart{display:block;width:100%;height:auto;fill:none;stroke:none;overflow:visible}
.chart .grid{stroke:var(--grid);stroke-width:1}
.chart .tick{fill:var(--ink-3);font-size:11px}
.chart .axis-title{fill:var(--ink-2);font-size:12px}
.chart .ref{stroke:var(--ink-3);stroke-width:1.5;stroke-dasharray:6 4}
.chart .ref-label{fill:var(--ink-3);font-size:11px}
.chart .line{stroke:var(--series);stroke-width:2}
.chart .dot{fill:var(--series);stroke:var(--surface);stroke-width:2;transition:r .1s}
.chart .hit{fill:transparent;cursor:pointer;outline:none}
.chart .hit:hover+.dot,.chart .hit:focus+.dot{r:7}
.chart .hit:focus-visible{stroke:var(--accent);stroke-width:2}
.tip{position:absolute;pointer-events:none;background:var(--ink);color:var(--surface);font-size:12.5px;line-height:1.4;padding:6px 9px;border-radius:8px;white-space:nowrap;transform:translate(-50%,calc(-100% - 12px))}
table.cal-table{font-size:13px}
table.cal-table td,table.cal-table th{padding:6px 10px}
table.cal-table td.num{color:var(--ink);display:table-cell}
table.evidence th{text-transform:none;letter-spacing:0;font-size:13px;color:var(--ink-2);white-space:nowrap;width:1%;vertical-align:top}
table.evidence td.ev{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px;color:var(--ink-2);overflow-wrap:anywhere}
.viz{max-width:760px;margin:6px 0 4px}
.chart .fail{fill:var(--critical-wash)}
.chart .ci{stroke:var(--series);stroke-width:3;opacity:.45}
.chart .dot.bad{fill:var(--critical)}
.chart .row-label{fill:var(--ink-2);font-size:12px}
.chart .row-value{fill:var(--ink);font-size:12px;font-variant-numeric:tabular-nums}
.chart .mark{fill:var(--ink);stroke:var(--surface);stroke-width:2}
.chart .mark.best{fill:var(--good)}
.chart .mark-line{stroke:var(--ink-3);stroke-width:1;stroke-dasharray:2 3}
.viz-legend{margin:2px 0 0 56px}
.viz-legend i.mark{background:var(--ink)}
.viz-legend i.mark-best{background:var(--good)}
.summary{padding:14px 18px;margin-bottom:12px}
.summary ul{margin:6px 0 0;padding-left:20px;color:var(--ink-2)}
.summary li{margin:3px 0}
details.raw{margin-top:8px}
details.raw summary{cursor:pointer;color:var(--ink-3);font-size:13px;margin-bottom:6px}
tr.detail td{padding-top:6px}
.hidden{display:none}
.empty{padding:24px;text-align:center;color:var(--ink-3)}
footer{margin-top:28px;color:var(--ink-3);font-size:12.5px;text-align:center}
footer a{color:inherit}
@media (max-width:720px){.tiles{grid-template-columns:repeat(2,1fr)}.cal-body{grid-template-columns:1fr}.hero .value{font-size:36px}input[type=search]{margin-left:0;width:100%}
  th:nth-child(5),td.num{display:none}}
@media print{.filters{display:none}tr.detail.hidden{display:table-row}}
"""

JS = """
(() => {
  const rows = [...document.querySelectorAll('tr.row')];
  const stages = [...document.querySelectorAll('tr.stage')];
  const chips = [...document.querySelectorAll('.chip')];
  const stageSel = document.getElementById('f-stage');
  const search = document.getElementById('f-search');
  const empty = document.getElementById('empty');
  let outcome = 'all';
  function apply() {
    const q = search.value.trim().toLowerCase();
    let shown = 0;
    rows.forEach(r => {
      const ok = (outcome === 'all' || r.dataset.outcome === outcome || (outcome === 'failed' && r.dataset.outcome === 'error'))
        && (!stageSel.value || r.dataset.stage === stageSel.value)
        && (!q || r.dataset.search.includes(q));
      r.classList.toggle('hidden', !ok);
      const d = document.getElementById(r.getAttribute('aria-controls'));
      if (!ok && d) { d.classList.add('hidden'); r.setAttribute('aria-expanded', 'false'); }
      if (ok) shown++;
    });
    stages.forEach(s => {
      const any = rows.some(r => r.dataset.stage === s.dataset.stage && !r.classList.contains('hidden'));
      s.classList.toggle('hidden', !any);
    });
    empty.classList.toggle('hidden', shown > 0);
  }
  chips.forEach(c => c.addEventListener('click', () => {
    chips.forEach(x => x.setAttribute('aria-pressed', String(x === c)));
    outcome = c.dataset.outcome; apply();
  }));
  stageSel.addEventListener('change', apply);
  search.addEventListener('input', apply);
  function toggle(r) {
    const d = document.getElementById(r.getAttribute('aria-controls'));
    if (!d) return;
    const open = d.classList.toggle('hidden') === false;
    r.setAttribute('aria-expanded', String(open));
  }
  document.querySelectorAll('.cal-plot').forEach(plot => {
    const tip = plot.querySelector('.tip');
    const show = h => {
      const box = plot.getBoundingClientRect(), dot = h.getBoundingClientRect();
      tip.textContent = h.dataset.tip;
      tip.style.left = (dot.left + dot.width / 2 - box.left) + 'px';
      tip.style.top = (dot.top + dot.height / 2 - box.top) + 'px';
      tip.classList.remove('hidden');
    };
    plot.querySelectorAll('.hit').forEach(h => {
      ['pointerenter', 'focus'].forEach(e => h.addEventListener(e, () => show(h)));
      ['pointerleave', 'blur'].forEach(e => h.addEventListener(e, () => tip.classList.add('hidden')));
    });
  });
  rows.forEach(r => {
    r.addEventListener('click', () => toggle(r));
    r.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggle(r); } });
  });
})();
"""


def evidence_rows(ev: dict[str, Any], t) -> list[tuple[str, str]]:
    """(label, text) rows of the evidence, shared by the HTML and Markdown reports."""
    rows = []
    for key, f in (ev.get("files") or {}).items():
        label = t(f"ev_file_{key}") if t(f"ev_file_{key}") != f"ev_file_{key}" else key
        if f.get("error"):
            rows.append((label, f"{f['path']} · {t('ev_error')}: {f['error']}"))
        elif f.get("exists"):
            rows.append((label, f"{f['path']} · sha256 {f['sha256'][:12]} · {f['size_bytes']:,} B"))
        else:
            rows.append((label, f"{f['path']} · {t('ev_missing')}"))
    code = ev.get("code")
    if code:
        rows.append((t("ev_code"), f"{code['commit'][:12]} ({code['branch']})"
                     + (f" · {t('ev_uncommitted')}" if code.get("uncommitted_changes") else "")))
    elif "code" in ev:
        rows.append((t("ev_code"), t("ev_no_git")))
    if ev.get("versions"):
        rows.append((t("ev_versions"), ", ".join(f"{k} {v}" for k, v in ev["versions"].items())))
    if ev.get("command"):
        rows.append((t("ev_command"), ev["command"]))
    if ev.get("changed_during_run"):
        rows.append((t("ev_changed"), ", ".join(ev["changed_during_run"])))
    for part, error in (ev.get("errors") or {}).items():
        rows.append((t("ev_error"), f"{part}: {error}"))
    return rows


def _status(outcome: str, t: Callable[[str], str]) -> str:
    tone, icon = OUTCOME_STYLE.get(outcome, ("neutral", "skip"))
    return f'<span class="status tone-{tone}">{ICONS[icon]}{escape(t(outcome))}</span>'


def _severity(severity: str, t: Callable[[str], str], active: bool = True) -> str:
    """Colored when the test failed; neutral otherwise (it is only the potential impact)."""
    tone = ("critical" if severity == "NO-GO" else "warning") if active else "neutral"
    return f'<span class="sev tone-{tone}">{escape(t(severity))}</span>'


def _calibration_chart(r: dict[str, Any], t: Callable[[str], str]) -> str:
    """Reliability diagram for one calibration check: observed rate vs mean predicted probability per bin."""
    d = r["details"]
    bins = d["calibration_bins"]
    w, h, left, right, top, bottom = 360, 300, 46, 14, 12, 44
    x = lambda v: left + v * (w - left - right)  # noqa: E731
    y = lambda v: h - bottom - v * (h - top - bottom)  # noqa: E731

    parts = []
    for v in (0, 0.25, 0.5, 0.75, 1):
        parts.append(f'<line class="grid" x1="{x(0)}" x2="{x(1)}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>')
        parts.append(f'<text class="tick" x="{x(0) - 8}" y="{y(v) + 4:.1f}" text-anchor="end">{v:g}</text>')
        parts.append(f'<text class="tick" x="{x(v):.1f}" y="{h - bottom + 18}" text-anchor="middle">{v:g}</text>')
    parts.append(f'<text class="axis-title" x="{x(0.5):.1f}" y="{h - 6}" text-anchor="middle">{escape(t("cal_predicted"))}</text>')
    parts.append(
        f'<text class="axis-title" transform="translate(12 {y(0.5):.1f}) rotate(-90)" text-anchor="middle">'
        f'{escape(t("cal_observed"))}</text>'
    )
    parts.append(f'<line class="ref" x1="{x(0)}" y1="{y(0)}" x2="{x(1)}" y2="{y(1)}"/>')
    # label sits left of the line's top end, so the dashes never run through it
    parts.append(f'<text class="ref-label" x="{x(0.9):.1f}" y="{y(1) + 14}" text-anchor="end">{escape(t("cal_perfect"))}</text>')
    points = " ".join(f'{x(b["mean_predicted"]):.1f},{y(b["observed_rate"]):.1f}' for b in bins)
    parts.append(f'<polyline class="line" points="{points}"/>')
    for b in bins:
        cx, cy = x(b["mean_predicted"]), y(b["observed_rate"])
        tip = (
            f'{b["from"]:g}–{b["to"]:g} · {t("cal_n")} {b["n"]} · '
            f'{t("cal_predicted")} {b["mean_predicted"]:.3f} · {t("cal_observed")} {b["observed_rate"]:.3f}'
        )
        parts.append(
            f'<circle class="hit" cx="{cx:.1f}" cy="{cy:.1f}" r="12" tabindex="0" data-tip="{escape(tip)}">'
            f"<title>{escape(tip)}</title></circle>"
            f'<circle class="dot" cx="{cx:.1f}" cy="{cy:.1f}" r="5"/>'
        )
    rows = "".join(
        f'<tr><td>{b["from"]:g}–{b["to"]:g}</td><td class="num">{b["n"]}</td>'
        f'<td class="num">{b["mean_predicted"]:.3f}</td><td class="num">{b["observed_rate"]:.3f}</td></tr>'
        for b in bins
    )
    label = f'{t("calibration")} {r["name"]}: ECE {d["ece"]} (max {d["max_ece"]})'
    return (
        f'<div class="card cal"><div class="cal-head"><b>{escape(r["name"])}</b>{_status(r["outcome"], t)}'
        f'<span class="ece">ECE {d["ece"]} · max {d["max_ece"]} · {escape(str(d.get("split", "test")))}</span></div>'
        f'<p class="cal-note">{escape(t("cal_note"))}</p>'
        f'<div class="cal-body"><div class="cal-plot">'
        f'<svg class="chart" viewBox="0 0 {w} {h}" role="img" aria-label="{escape(label)}">'
        f'{"".join(parts)}</svg><div class="tip hidden" role="status"></div></div>'
        f'<table class="cal-table"><thead><tr>'
        f'<th>{escape(t("cal_bin"))}</th><th style="text-align:right">{escape(t("cal_n"))}</th>'
        f'<th style="text-align:right">{escape(t("cal_predicted"))}</th>'
        f'<th style="text-align:right">{escape(t("cal_observed"))}</th></tr></thead><tbody>{rows}</tbody></table></div></div>'
    )


# ---------------------------------------------------------------- check charts
def _n(v: float) -> str:
    """Short number for chart labels."""
    return f"{v:.3g}" if abs(v) < 1000 else f"{v:,.0f}"


def _pct(v: float) -> str:
    return f"{v * 100:+.1f}%"


def _nice_range(lo: float, hi: float, n: int = 4) -> tuple[float, float, list[float]]:
    """Round [lo, hi] outwards to a readable step and return (lo, hi, ticks)."""
    import math
    span = (hi - lo) or abs(hi) or 1.0
    raw = span / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    lo, hi = math.floor(lo / step + 1e-9) * step, math.ceil(hi / step - 1e-9) * step
    ticks = [round(lo + i * step, 10) for i in range(int(round((hi - lo) / step)) + 1)]
    return lo, hi, ticks


def _dot_chart(rows: list[dict[str, Any]], t: Callable[[str], str], fmt: Callable[[float], str] = _n,
               label: str = "") -> str:
    """One row per value: a dot, an optional interval line and the area that fails the threshold.

    rows: {label, value, low?, high?, min?, max?, ok}
    """
    if not rows:
        return ""
    nums = [v for r in rows for v in (r["value"], r.get("low"), r.get("high"), r.get("min"), r.get("max"))
            if v is not None]
    lo, hi = min(nums), max(nums)
    pad = (hi - lo) * 0.15 or 0.05
    lo, hi = lo - pad, hi + pad
    if min(nums) >= 0:
        lo = max(lo, 0.0)
    if max(nums) <= 1 and min(nums) >= 0:
        hi = min(hi, 1.0)
    lo, hi, ticks = _nice_range(lo, hi)
    w, left, right, top, row_h = 720, 230, 70, 26, 30
    h = top + row_h * len(rows) + 34
    x = lambda v: left + (v - lo) / ((hi - lo) or 1) * (w - left - right)  # noqa: E731
    parts = []
    for v in ticks:
        parts.append(f'<line class="grid" x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{top - 6}" y2="{h - 30}"/>')
        parts.append(f'<text class="tick" x="{x(v):.1f}" y="{h - 12}" text-anchor="middle">{escape(fmt(v))}</text>')
    shared_min = {r.get("min") for r in rows}
    shared_max = {r.get("max") for r in rows}
    for i, r in enumerate(rows):
        cy = top + row_h * i + row_h / 2
        y0 = cy - row_h / 2 + 3
        if r.get("min") is not None:
            parts.append(f'<rect class="fail" x="{x(lo):.1f}" y="{y0:.1f}" width="{x(r["min"]) - x(lo):.1f}" height="{row_h - 6}"/>')
        if r.get("max") is not None:
            parts.append(f'<rect class="fail" x="{x(r["max"]):.1f}" y="{y0:.1f}" width="{x(hi) - x(r["max"]):.1f}" height="{row_h - 6}"/>')
        text = str(r["label"])
        text = text if len(text) <= 34 else text[:33] + "…"      # the full label is in the tooltip
        parts.append(f'<text class="row-label" x="{left - 12}" y="{cy + 4:.1f}" text-anchor="end">{escape(text)}</text>')
        if r.get("low") is not None and r.get("high") is not None:
            parts.append(f'<line class="ci" x1="{x(r["low"]):.1f}" x2="{x(r["high"]):.1f}" y1="{cy:.1f}" y2="{cy:.1f}"/>')
        tip = f'{r["label"]}: {fmt(r["value"])}'
        if r.get("low") is not None and r.get("high") is not None:
            tip += f' (95% {fmt(r["low"])} – {fmt(r["high"])})'
        for key, sign in (("min", "≥"), ("max", "≤")):
            if r.get(key) is not None:
                tip += f' · {t("threshold")} {sign} {fmt(r[key])}'
        cls = "dot" if r.get("ok", True) else "dot bad"
        parts.append(
            f'<circle class="hit" cx="{x(r["value"]):.1f}" cy="{cy:.1f}" r="12" tabindex="0" data-tip="{escape(tip)}">'
            f'<title>{escape(tip)}</title></circle><circle class="{cls}" cx="{x(r["value"]):.1f}" cy="{cy:.1f}" r="5.5"/>'
        )
        parts.append(f'<text class="row-value" x="{w - right + 10}" y="{cy + 4:.1f}">{escape(fmt(r["value"]))}</text>')
    # one dashed line when every row shares the same threshold
    for bound in (shared_min, shared_max):
        if len(bound) == 1 and None not in bound:
            b = bound.pop()
            parts.append(f'<line class="ref" x1="{x(b):.1f}" x2="{x(b):.1f}" y1="{top - 10}" y2="{h - 30}"/>')
            parts.append(f'<text class="ref-label" x="{x(b):.1f}" y="{top - 14}" text-anchor="middle">'
                         f'{escape(t("threshold"))} {escape(fmt(b))}</text>')
    return (f'<div class="cal-plot viz"><svg class="chart" viewBox="0 0 {w} {h}" role="img" aria-label="{escape(label)}">'
            f'{"".join(parts)}</svg><div class="tip hidden" role="status"></div></div>')


def _cost_chart(d: dict[str, Any], t: Callable[[str], str]) -> str:
    curve = d.get("cost_curve")
    if not curve:
        return ""
    w, h, left, right, top, bottom = 680, 300, 56, 150, 16, 44
    ys = [c for _, c in curve] + [d["act_on_none"], d["act_on_all"]]
    lo, hi, ticks = _nice_range(min(ys + [0.0]), max(ys) * 1.05 or 1.0)
    x = lambda v: left + v * (w - left - right)  # noqa: E731
    y = lambda v: h - bottom - (v - lo) / ((hi - lo) or 1) * (h - top - bottom)  # noqa: E731
    parts = []
    for v in ticks:
        parts.append(f'<line class="grid" x1="{x(0)}" x2="{x(1)}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>')
        parts.append(f'<text class="tick" x="{x(0) - 8}" y="{y(v) + 4:.1f}" text-anchor="end">{escape(_n(v))}</text>')
    for v in (0, 0.25, 0.5, 0.75, 1):
        parts.append(f'<text class="tick" x="{x(v):.1f}" y="{h - bottom + 18}" text-anchor="middle">{v:g}</text>')
    parts.append(f'<text class="axis-title" x="{x(0.5):.1f}" y="{h - 6}" text-anchor="middle">{escape(t("cost_x"))}</text>')
    parts.append(f'<text class="axis-title" transform="translate(14 {y((lo + hi) / 2):.1f}) rotate(-90)" '
                 f'text-anchor="middle">{escape(t("cost_y"))}</text>')
    for key, label in (("act_on_none", "act_none"), ("act_on_all", "act_all")):
        parts.append(f'<line class="ref" x1="{x(0)}" x2="{x(1)}" y1="{y(d[key]):.1f}" y2="{y(d[key]):.1f}"/>')
        parts.append(f'<text class="ref-label" x="{x(1) + 8}" y="{y(d[key]) + 4:.1f}">{escape(t(label))} {escape(_n(d[key]))}</text>')
    pts = " ".join(f"{x(g):.1f},{y(c):.1f}" for g, c in curve)
    parts.append(f'<polyline class="line" points="{pts}"/>')
    marks = [(d["threshold"], d["cost_per_row"], "cost_current", "mark")]
    if d.get("best_threshold") is not None:
        marks.append((d["best_threshold"], d["best_cost_per_row"], "cost_best", "mark best"))
    legend = []
    for th, cost, key, cls in marks:
        tip = f'{t(key)}: {th:g} · {t("cost_y")} {cost:.2f}'
        parts.append(f'<line class="mark-line" x1="{x(th):.1f}" x2="{x(th):.1f}" y1="{top}" y2="{h - bottom}"/>')
        parts.append(f'<circle class="hit" cx="{x(th):.1f}" cy="{y(cost):.1f}" r="12" tabindex="0" data-tip="{escape(tip)}">'
                     f'<title>{escape(tip)}</title></circle><circle class="{cls}" cx="{x(th):.1f}" cy="{y(cost):.1f}" r="6"/>')
        legend.append(f'<span><i class="{cls.replace(" ", "-")}"></i>{escape(t(key))}: {th:g} → {cost:.2f}</span>')
    label = f'{t("cost_title")}: {d["cost_per_row"]} @ {d["threshold"]}'
    return (f'<div class="cal-plot viz"><svg class="chart" viewBox="0 0 {w} {h}" role="img" aria-label="{escape(label)}">'
            f'{"".join(parts)}</svg><div class="tip hidden" role="status"></div>'
            f'<div class="legend viz-legend">{"".join(legend)}</div></div>')


def _check_chart(r: dict[str, Any], t: Callable[[str], str]) -> str:
    """The chart for one check, chosen by the shape of its details; '' when there is none."""
    d = r.get("details") or {}
    ok = r["outcome"] != "failed"
    if "scores" in d and (d.get("min") or d.get("max")):
        rows = []
        for metric, value in d["scores"].items():
            low, high = (d.get("intervals") or {}).get(metric, (None, None))
            mn, mx = (d.get("min") or {}).get(metric), (d.get("max") or {}).get(metric)
            bad = (mn is not None and (low if low is not None else value) < mn) or \
                  (mx is not None and (high if high is not None else value) > mx)
            rows.append({"label": metric, "value": value, "low": low, "high": high, "min": mn, "max": mx, "ok": not bad})
        note = t("viz_note") if d.get("intervals") else t("viz_note_plain")
        return f'<p class="cal-note">{escape(note)}</p>' + _dot_chart(rows, t, label=r["name"])
    for what in ("segments", "periods"):
        if isinstance(d.get(what), dict) and d[what]:
            groups = d[what].items() if what == "segments" else sorted(d[what].items())
            rows = []
            for name, g in groups:
                metric = next(k for k in g if k != "n")
                value = g[metric]
                bad = (d.get("min_value") is not None and value < d["min_value"]) or \
                      (d.get("max_value") is not None and value > d["max_value"])
                rows.append({"label": f"{name} (n={g['n']})", "value": value, "min": d.get("min_value"),
                             "max": d.get("max_value"), "ok": not bad})
            return f'<p class="cal-note">{escape(t("viz_note_plain"))}</p>' + _dot_chart(rows, t, label=r["name"])
    for key, limit in (("psi", "max_psi"), ("single_feature_auc", "max")):
        if isinstance(d.get(key), dict) and d[key]:
            items = sorted(d[key].items(), key=lambda kv: -kv[1])[:15]
            rows = [{"label": c, "value": v, "max": d.get(limit), "ok": d.get(limit) is None or v <= d[limit]}
                    for c, v in items]
            return f'<p class="cal-note">{escape(t("viz_note_plain"))}</p>' + _dot_chart(rows, t, label=r["name"])
    if "cost_curve" in d:
        return f'<p class="cal-note">{escape(t("cost_note"))}</p>' + _cost_chart(d, t)
    if "max_relative_degradation" in d:
        margin = -d["max_relative_degradation"]
        rows = []
        for metric, m in d.items():
            if not isinstance(m, dict) or "relative_change" not in m:
                continue
            low, high = (m.get("change_interval") or (None, None))
            # overall: the pessimistic end must clear the margin; a segment fails only when even its
            # optimistic end is beyond it (as in production_comparison)
            rows.append({"label": metric, "value": m["relative_change"], "low": low, "high": high, "min": margin,
                         "ok": (low if low is not None else m["relative_change"]) >= margin})
            for seg, sm in (m.get("segments") or {}).items():
                slow, shigh = (sm.get("change_interval") or (None, None))
                rows.append({"label": f"{metric} · {seg}", "value": sm["relative_change"], "low": slow, "high": shigh,
                             "min": margin, "ok": (shigh if shigh is not None else sm["relative_change"]) >= margin})
        if rows:
            return f'<p class="cal-note">{escape(t("viz_note"))}</p>' + _dot_chart(rows, t, fmt=_pct, label=r["name"])
    return ""


def _summary(data: dict[str, Any], t: Callable[[str], str]) -> list[str]:
    """A few sentences computed from the results: no text is generated, every number is measured."""
    out: list[str] = []
    measured = [r for r in data["results"] if r["outcome"] in ("passed", "failed")]
    if data.get("stages", {}).get("model_gate") == "NOT RUN":
        out.append(t("sum_not_run"))
    # performance: the metric closest to its threshold
    closest = None
    for r in measured:
        d = r.get("details") or {}
        if "scores" not in d:
            continue
        for metric, value in d["scores"].items():
            low, high = (d.get("intervals") or {}).get(metric, (None, None))
            for bound, sign in (((d.get("min") or {}).get(metric), 1), ((d.get("max") or {}).get(metric), -1)):
                if bound is None:
                    continue
                edge = (low if sign == 1 else high)
                margin = (value - bound) * sign
                if closest is None or margin < closest[0]:
                    closest = (margin, metric, value, bound, edge, sign)
    if closest:
        margin, metric, value, bound, edge, sign = closest
        side = t("above") if value >= bound else t("below")
        key = "sum_perf" if edge is not None else "sum_perf_plain"
        out.append(t(key).format(metric=metric, value=_n(value), margin=_n(abs(margin)), side=side,
                                 bound=_n(bound), low=_n(edge) if edge is not None else ""))
    for r in measured:
        d = r.get("details") or {}
        for what in ("segments", "periods"):
            groups = d.get(what)
            if isinstance(groups, dict) and groups and d.get("min_value") is not None:
                name, g = min(groups.items(), key=lambda kv: next(v for k, v in kv[1].items() if k != "n"))
                metric = next(k for k in g if k != "n")
                out.append(t("sum_segment").format(what=t(what[:-1]), label=name, metric=metric, value=_n(g[metric]),
                                                   n=g["n"], bound=_n(d["min_value"])))
                break
    for r in measured:
        d = r.get("details") or {}
        if "cost_curve" in d:
            baseline = min(d["act_on_none"], d["act_on_all"])
            if d["cost_per_row"] < baseline:
                out.append(t("sum_cost").format(threshold=d["threshold"], cost=f'{d["cost_per_row"]:.2f}',
                                                baseline=f"{baseline:.2f}",
                                                saving=f"{(1 - d['cost_per_row'] / baseline) * 100:.0f}%" if baseline else "—"))
            else:
                out.append(t("sum_cost_worse").format(threshold=d["threshold"], cost=f'{d["cost_per_row"]:.2f}',
                                                      baseline=f"{baseline:.2f}"))
            if d.get("best_threshold") is not None and d["best_threshold"] != d["threshold"]:
                out.append(t("sum_cost_best").format(best=d["best_threshold"], best_cost=f'{d["best_cost_per_row"]:.2f}'))
            break
    for r in measured:
        d = r.get("details") or {}
        if isinstance(d.get("psi"), dict) and d["psi"]:
            col, v = max(d["psi"].items(), key=lambda kv: kv[1])
            out.append(t("sum_drift").format(column=col, value=_n(v), limit=_n(d["max_psi"])))
            break
    for r in measured:
        d = r.get("details") or {}
        if "max_relative_degradation" in d:
            for metric, m in d.items():
                if isinstance(m, dict) and "relative_change" in m:
                    low, high = m.get("change_interval") or (m["relative_change"], m["relative_change"])
                    out.append(t("sum_prod").format(metric=metric, change=_pct(m["relative_change"]),
                                                    low=_pct(low), high=_pct(high)))
                    break
            break
    return out


def _glance(data: dict[str, Any], t: Callable[[str], str]) -> str:
    """Summary sentences plus the two charts people ask about first: performance and cost."""
    measured = [r for r in data["results"] if r["outcome"] in ("passed", "failed")]
    sentences = _summary(data, t)
    blocks = []
    if sentences:
        items = "".join(f"<li>{escape(x)}</li>" for x in sentences)
        blocks.append(f'<div class="card summary"><b>{escape(t("summary"))}</b><ul>{items}</ul></div>')
    perf = next((r for r in measured if "scores" in (r.get("details") or {}) and (r["details"].get("intervals"))), None)
    if perf:
        blocks.append(f'<div class="card cal"><div class="cal-head"><b>{escape(t("perf_title"))}</b>'
                      f'<span class="ece">{escape(perf["name"])}</span>{_status(perf["outcome"], t)}</div>'
                      f'{_check_chart(perf, t)}</div>')
    cost = next((r for r in measured if "cost_curve" in (r.get("details") or {})), None)
    if cost:
        blocks.append(f'<div class="card cal"><div class="cal-head"><b>{escape(t("cost_title"))}</b>'
                      f'<span class="ece">{escape(cost["name"])}</span>{_status(cost["outcome"], t)}</div>'
                      f'{_check_chart(cost, t)}</div>')
    return f'<h2>{escape(t("glance"))}</h2>{"".join(blocks)}' if blocks else ""


def _stage_name(stage: str, t: Callable[[str], str]) -> str:
    key = f"stage_{stage}"
    label = t(key)
    return label if label != key else stage.replace("_", " ").capitalize()


def render_html(data: dict[str, Any], t: Callable[[str], str], history: list[dict[str, Any]] | None = None) -> str:
    decision = data["decision"]
    tone, icon = DECISION_STYLE[decision]
    s = data["summary"]
    failed = s["failed"] + s["error"]
    blocking, conditional = data["blocking_failures"], data["conditional_failures"]
    results = data["results"]

    if decision == "GO":
        sub = t("hero_go")
    elif decision == "CONDITIONAL GO":
        sub = t("hero_conditional").format(n=len(conditional))
    else:
        sub = t("hero_nogo").format(n=len(blocking))
    partial_badge = ""
    if data.get("partial_run"):
        # A partial GO must not read as "ready for production"
        sub = data["partial_note"]
        partial_badge = f'<span class="partial">⚠ {escape(t("partial_run"))}</span>'

    # ---------------------------------------------------------------- tiles + distribution
    tiles = "".join(
        f'<div class="card tile"><div class="t-label">{escape(label)}</div><div class="t-value">{value}</div></div>'
        for label, value in [
            (t("total"), s["total"]),
            (t("passed"), s["passed"]),
            (t("failed"), failed),
            (t("skipped"), s["skipped"]),
        ]
    )
    parts = [("passed", s["passed"], "var(--good)"), ("failed", failed, "var(--critical)"), ("skipped", s["skipped"], "var(--neutral)")]
    total = max(s["total"], 1)
    bar = "".join(
        f'<span style="width:{v / total * 100:.3f}%;background:{c}" title="{escape(t(k))}: {v}"></span>'
        for k, v, c in parts
        if v
    )
    legend = "".join(
        f'<span><i style="background:{c}"></i>{escape(t(k))} · {v} ({v / total * 100:.0f}%)</span>' for k, v, c in parts
    )
    dist = (
        f'<div class="card dist" role="img" aria-label="{escape(t("distribution"))}: '
        + ", ".join(f"{t(k)} {v}" for k, v, _ in parts)
        + f'"><div class="bar">{bar}</div><div class="legend">{legend}</div></div>'
    )

    # ---------------------------------------------------------------- history
    history_html = ""
    if history and len(history) > 1:
        pills = []
        for i, run in enumerate(history):
            r_tone, r_icon = DECISION_STYLE.get(run["decision"], ("neutral", "skip"))
            when = run["generated_at"].replace("T", " ")[:16]
            current = " current" if i == len(history) - 1 else ""
            pills.append(
                f'<span class="run tone-{r_tone}{current}">{ICONS[r_icon]}{escape(t(run["decision"]))}'
                f"<small>{escape(when)}</small></span>"
            )
        history_html = f'<h2>{escape(t("history"))}</h2><div class="card history">{"".join(pills)}</div>'

    # ---------------------------------------------------------------- stages
    stages_html = ""
    if data.get("stages"):
        pills = []
        # stage_decision, not decision: that name holds the overall decision shown in the hero
        for stage, stage_decision in data["stages"].items():
            s_tone, s_icon = DECISION_STYLE.get(stage_decision, ("neutral", "skip"))
            label = t("not_run") if stage_decision == "NOT RUN" else t(stage_decision)
            pills.append(f'<span class="st tone-{s_tone}">{ICONS[s_icon]}{escape(_stage_name(stage, t))}'
                         f"<small>{escape(label)}</small></span>")
        stages_html = f'<h2>{escape(t("stages"))}</h2><div class="card history">{"".join(pills)}</div>'

    # ---------------------------------------------------------------- evidence
    evidence_html = ""
    if data.get("evidence"):
        rows = "".join(
            f'<tr><th scope="row">{escape(label)}</th><td class="ev">{escape(value)}</td></tr>'
            for label, value in evidence_rows(data["evidence"], t)
        )
        evidence_html = (
            f'<h2>{escape(t("evidence"))}</h2><p class="cal-note">{escape(t("evidence_note"))}</p>'
            f'<div class="card" style="overflow:auto"><table class="evidence"><tbody>{rows}</tbody></table></div>'
        )

    # ---------------------------------------------------------------- issues
    issues_html = ""
    if blocking or conditional:
        items = []
        for r in blocking + conditional:
            i_tone = "critical" if r["severity"] == "NO-GO" else "warning"
            i_icon = "cross" if i_tone == "critical" else "alert"
            items.append(
                f'<div class="card issue tone-{i_tone}"><span class="ico">{ICONS[i_icon]}</span><div>'
                f'<b>{escape(r["name"])} {_severity(r["severity"], t)}</b>'
                f'<div class="msg">{escape(r["message"] or r["outcome"])}</div></div></div>'
            )
        issues_html = f'<h2>{escape(t("needs_attention"))}</h2><div class="issues">{"".join(items)}</div>'

    # ---------------------------------------------------------------- calibration charts
    calibrated = [
        r for r in results
        if r["outcome"] in ("passed", "failed") and (r.get("details") or {}).get("calibration_bins")
    ]
    calibration_html = (
        f'<h2>{escape(t("calibration"))}</h2>{"".join(_calibration_chart(r, t) for r in calibrated)}'
        if calibrated else ""
    )

    # ---------------------------------------------------------------- table
    stages_seen: list[str] = []
    body = []
    for idx, r in enumerate(results):
        if r["stage"] not in stages_seen:
            stages_seen.append(r["stage"])
            body.append(
                f'<tr class="stage" data-stage="{escape(r["stage"])}"><td colspan="5">{escape(_stage_name(r["stage"], t))}</td></tr>'
            )
        detail = json.dumps(r.get("details") or {}, ensure_ascii=False, indent=2, default=str)
        search_text = f'{r["name"]} {r["stage"]} {r["message"]}'.lower()
        body.append(
            f'<tr class="row" tabindex="0" role="button" aria-expanded="false" aria-controls="d{idx}" '
            f'data-outcome="{escape(r["outcome"])}" data-stage="{escape(r["stage"])}" data-search="{escape(search_text)}">'
            f"<td>{_status(r['outcome'], t)}</td><td><b>{escape(r['name'])}</b></td>"
            f"<td>{_severity(r['severity'], t, active=r['outcome'] in ('failed', 'error'))}</td>"
            f'<td class="msg">{escape(r["message"] or "—")}</td><td class="num">{r["duration_s"]:.2f}s</td></tr>'
            f'<tr class="detail hidden" id="d{idx}"><td colspan="5">{_check_chart(r, t)}'
            f'<details class="raw"><summary>{escape(t("raw_details"))}</summary><pre>{escape(detail)}</pre></details></td></tr>'
        )
    counts = {"all": s["total"], "failed": failed, "passed": s["passed"], "skipped": s["skipped"]}
    chips = "".join(
        f'<button class="chip" type="button" data-outcome="{k}" aria-pressed="{str(k == "all").lower()}">'
        f'{escape(t("filter_" + k))}<span class="n">{n}</span></button>'
        for k, n in counts.items()
    )
    stage_opts = f'<option value="">{escape(t("all_stages"))}</option>' + "".join(
        f'<option value="{escape(st)}">{escape(_stage_name(st, t))}</option>' for st in stages_seen
    )
    table = (
        f'<h2>{escape(t("all_results"))}</h2>'
        f'<div class="filters" role="group" aria-label="{escape(t("filters"))}">{chips}'
        f'<select id="f-stage" aria-label="{escape(t("stage"))}">{stage_opts}</select>'
        f'<input id="f-search" type="search" placeholder="{escape(t("search"))}" aria-label="{escape(t("search"))}"></div>'
        f'<div class="card" style="overflow:auto"><table><thead><tr><th>{escape(t("result"))}</th><th>{escape(t("test"))}</th>'
        f'<th>{escape(t("severity"))}</th><th>{escape(t("message"))}</th>'
        f'<th style="text-align:right">{escape(t("duration_short"))}</th></tr></thead><tbody>{"".join(body)}</tbody></table>'
        f'<div id="empty" class="empty hidden">{escape(t("no_match"))}</div></div>'
    )

    title = f'{t("title")} — {data["project"]}'
    return f"""<!DOCTYPE html>
<html lang="{escape(data.get("language", "en"))}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(t(decision))} · {escape(title)}</title>
<style>{CSS}</style>
</head>
<body>
<div class="wrap">
  <header class="top">
    <div><div class="eyebrow" lang="en">AI / ML Quality Gate</div><h1>{escape(title)}</h1></div>
    <div class="meta">{escape(t("generated"))}: {escape(data["generated_at"].replace("T", " "))}</div>
  </header>

  <section class="card hero tone-{tone}" aria-label="{escape(t("decision"))}">
    <div class="badge">{ICONS[icon]}</div>
    <div>
      <div class="label">{escape(t("decision"))}</div>
      <div class="value">{escape(t(decision))}{partial_badge}</div>
      <div class="sub">{escape(sub)}</div>
    </div>
  </section>

  <div class="tiles">{tiles}</div>
  {dist}
  {stages_html}
  {history_html}
  {issues_html}
  {_glance(data, t)}
  {calibration_html}
  {table}
  {evidence_html}

  <footer>aiml-quality-framework · <a href="https://github.com/hzrylmz/aiml-quality-framework">github.com/hzrylmz/aiml-quality-framework</a></footer>
</div>
<script>{JS}</script>
</body>
</html>
"""
