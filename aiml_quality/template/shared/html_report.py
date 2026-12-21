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
            f'<tr class="detail hidden" id="d{idx}"><td colspan="5"><pre>{escape(detail)}</pre></td></tr>'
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
  {calibration_html}
  {table}
  {evidence_html}

  <footer>aiml-quality-framework · <a href="https://github.com/hzrylmz/aiml-quality-framework">github.com/hzrylmz/aiml-quality-framework</a></footer>
</div>
<script>{JS}</script>
</body>
</html>
"""
