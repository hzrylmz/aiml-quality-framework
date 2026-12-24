"""GO / CONDITIONAL GO / NO-GO decision engine.

Collects test results, makes the final decision based on severity and
writes JSON + Markdown reports.

Decision logic:
    * At least one failed (failed / error) test with severity NO-GO -> NO-GO
    * Only CONDITIONAL GO failures                                  -> CONDITIONAL GO
    * No failures                                                   -> GO
    * SKIPPED tests do not affect the decision; they are listed as notes.
    * Failed tests without a severity are treated as NO-GO (fail safe).

Report settings (configs/gatekeeper_rules.yaml -> report):
    language  : "en" (default) or "tr"
    formats   : any of json, html, md (default: json, html)
    keep_last : 0 (default) = only latest_report.* is written and overwritten on every run;
                N > 0 = also keep the last N timestamped reports (older ones are deleted)

Partial runs (-k, -m, a single file or test, a run stopped early) are flagged in every
report and written to partial_report.* so they never replace latest_report.*.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

from shared.html_report import evidence_rows, render_html

SUPPORTED_FORMATS = ("json", "html", "md")
STAMPED = re.compile(r"^gatekeeper_report_(\d{8}_\d{6})\.(json|html|md)$")


class Severity(str, Enum):
    NO_GO = "NO-GO"
    CONDITIONAL_GO = "CONDITIONAL GO"

    @classmethod
    def parse(cls, value: str | None) -> "Severity":
        """Accepts English and Turkish spellings: 'CONDITIONAL GO', 'KOŞULLU GO', 'NO-GO', ..."""
        if value is None:
            return cls.NO_GO
        normalized = str(value).strip().upper().replace("_", " ").replace("-", " ")
        if normalized in {"CONDITIONAL GO", "CONDITIONAL", "KOŞULLU GO", "KOSULLU GO"}:
            return cls.CONDITIONAL_GO
        if normalized in {"NO GO", "NOGO"}:
            return cls.NO_GO
        raise ValueError(f"Invalid severity: {value!r} (expected NO-GO or CONDITIONAL GO)")


class Decision(str, Enum):
    GO = "GO"
    CONDITIONAL_GO = "CONDITIONAL GO"
    NO_GO = "NO-GO"


# Exit code of `pytest gatekeeper/tests` per decision, so a pipeline can branch on it.
# 2-5 are pytest's own codes (interrupted, internal error, usage error, no tests).
EXIT_CODES = {Decision.GO: 0, Decision.NO_GO: 1, Decision.CONDITIONAL_GO: 10}


def json_safe(value: Any) -> Any:
    """NaN / infinity are not valid JSON: written as null."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


# ---------------------------------------------------------------- i18n
TEXT: dict[str, dict[str, str]] = {
    "en": {
        "GO": "GO",
        "CONDITIONAL GO": "CONDITIONAL GO",
        "NO-GO": "NO-GO",
        "title": "Gatekeeper Decision Report",
        "decision": "Decision",
        "generated": "Generated",
        "total": "Total",
        "passed": "Passed",
        "failed": "Failed",
        "error": "Error",
        "skipped": "Skipped",
        "blocking": "🔴 Blocking violations (NO-GO)",
        "conditional": "🟡 Conditional violations (CONDITIONAL GO)",
        "skipped_section": "⏭️ Skipped tests (do not affect the decision)",
        "all_results": "All results",
        "stage": "Stage",
        "test": "Test",
        "severity": "Severity",
        "result": "Result",
        "duration": "Duration (s)",
        "terminal_title": "GATEKEEPER DECISION",
        "hero_go": "All checks passed. Ready for production.",
        "hero_conditional": "{n} conditional violation(s) need review and approval before going live.",
        "hero_nogo": "{n} blocking violation(s). Do not deploy.",
        "distribution": "Result distribution",
        "history": "Recent runs",
        "needs_attention": "Needs attention",
        "filters": "Filters",
        "filter_all": "All",
        "filter_failed": "Failed",
        "filter_passed": "Passed",
        "filter_skipped": "Skipped",
        "all_stages": "All stages",
        "search": "Search tests…",
        "message": "Message",
        "duration_short": "Time",
        "no_match": "No tests match the filters.",
        "stage_data_quality": "Data quality",
        "stage_business_rules": "Business rules",
        "stage_model_gate": "Model gate",
        "partial_run": "PARTIAL RUN",
        "partial_note": "Only part of the gate ran ({reasons}). This decision does not cover every rule "
        "and is not a release decision. Report written to partial_report.*, latest_report.* is unchanged.",
        "partial_deselected": "{n} test(s) deselected with -k / -m / --deselect",
        "partial_nodeid": "single tests selected",
        "partial_files": "only some test files selected",
        "partial_stopped": "run stopped early, {ran} of {total} tests ran",
        "stages": "Decision by stage",
        "not_run": "Not run",
        "evidence": "Evidence",
        "evidence_note": "What this decision was made on. The same SHA-256 fingerprint means the same file.",
        "ev_file_rules": "Rules",
        "ev_file_data": "Data",
        "ev_file_model": "Model",
        "ev_file_production_model": "Production model",
        "ev_file_train_data": "Train data",
        "ev_file_test_data": "Test data",
        "ev_code": "Code (git)",
        "ev_no_git": "not a git repository",
        "ev_uncommitted": "uncommitted changes",
        "ev_missing": "not found",
        "ev_versions": "Versions",
        "ev_command": "Command",
        "ev_changed": "Changed during the run",
        "ev_error": "Could not collect",
        "calibration": "Calibration",
        "cal_note": "Each point is a probability bin. On the dashed line the predicted probability matches the observed rate; "
        "above it the model under-predicts, below it over-predicts.",
        "cal_predicted": "Mean predicted probability",
        "cal_observed": "Observed positive rate",
        "cal_perfect": "Perfect calibration",
        "cal_bin": "Probability bin",
        "cal_n": "Samples",
        "glance": "Model at a glance",
        "summary": "Summary",
        "raw_details": "Raw details (JSON)",
        "threshold": "Threshold",
        "viz_note": "Dot: measured value. Line: 95% confidence interval. Shaded area: fails the threshold.",
        "viz_note_plain": "Dot: measured value. Shaded area: fails the threshold.",
        "perf_title": "Performance against thresholds",
        "cost_title": "Cost of errors by decision threshold",
        "cost_note": "Average cost per row if the model acted on every row with a probability at or above the threshold.",
        "cost_x": "Decision threshold",
        "cost_y": "Cost per row",
        "cost_current": "Threshold in use",
        "cost_best": "Cheapest",
        "act_none": "Act on no row",
        "act_all": "Act on every row",
        "sum_perf": "{metric} is {value}, {margin} {side} its threshold ({bound}); the pessimistic end of the interval is {low}.",
        "sum_perf_plain": "{metric} is {value}, {margin} {side} its threshold ({bound}).",
        "above": "above", "below": "below",
        "sum_segment": "Weakest {what}: {label} with {metric} {value} (n={n}); threshold {bound}.",
        "sum_cost": "At threshold {threshold} an error costs {cost} per row on average, {saving} less than the best trivial policy ({baseline}).",
        "sum_cost_worse": "At threshold {threshold} an error costs {cost} per row, not less than the best trivial policy ({baseline}).",
        "sum_cost_best": "The cheapest threshold on the test set is {best} ({best_cost} per row).",
        "sum_drift": "Largest train-test shift: {column} (PSI {value}, limit {limit}).",
        "sum_prod": "Against the production model, {metric} changed by {change} (95% interval {low} to {high}).",
        "sum_failed": "{n} check(s) failed: {names}.",
        "sum_not_run": "The model was not tested because the data has blocking failures.",
        "segment": "segment", "period": "period",
    },
    "tr": {
        "GO": "GO",
        "CONDITIONAL GO": "KOŞULLU GO",
        "NO-GO": "NO-GO",
        "title": "Gatekeeper Karar Raporu",
        "decision": "Karar",
        "generated": "Oluşturulma",
        "total": "Toplam",
        "passed": "Başarılı",
        "failed": "Başarısız",
        "error": "Hata",
        "skipped": "Atlanan",
        "blocking": "🔴 Engelleyici ihlaller (NO-GO)",
        "conditional": "🟡 Koşullu ihlaller (KOŞULLU GO)",
        "skipped_section": "⏭️ Atlanan testler (karara etki etmez)",
        "all_results": "Tüm sonuçlar",
        "stage": "Aşama",
        "test": "Test",
        "severity": "Önem",
        "result": "Sonuç",
        "duration": "Süre (s)",
        "terminal_title": "GATEKEEPER KARARI",
        "hero_go": "Tüm kontroller geçti. Canlıya çıkmaya hazır.",
        "hero_conditional": "{n} koşullu ihlal var; canlıya çıkmadan önce incelenip onaylanmalı.",
        "hero_nogo": "{n} engelleyici ihlal var. Canlıya çıkmayın.",
        "distribution": "Sonuç dağılımı",
        "history": "Son çalıştırmalar",
        "needs_attention": "İlgilenilmesi gerekenler",
        "filters": "Filtreler",
        "filter_all": "Tümü",
        "filter_failed": "Başarısız",
        "filter_passed": "Başarılı",
        "filter_skipped": "Atlanan",
        "all_stages": "Tüm aşamalar",
        "search": "Test ara…",
        "message": "Mesaj",
        "duration_short": "Süre",
        "no_match": "Filtrelere uyan test yok.",
        "stage_data_quality": "Veri kalitesi",
        "stage_business_rules": "İş kuralları",
        "stage_model_gate": "Model kapısı",
        "partial_run": "KISMİ KOŞU",
        "partial_note": "Kapının yalnızca bir kısmı çalıştı ({reasons}). Bu karar tüm kuralları kapsamaz, "
        "canlıya çıkış kararı değildir. Rapor partial_report.* dosyasına yazıldı, latest_report.* değişmedi.",
        "partial_deselected": "{n} test -k / -m / --deselect ile dışarıda bırakıldı",
        "partial_nodeid": "tek tek testler seçildi",
        "partial_files": "test dosyalarının yalnızca bir kısmı seçildi",
        "partial_stopped": "koşu erken durdu, {total} testten {ran} tanesi çalıştı",
        "stages": "Aşama bazlı karar",
        "not_run": "Çalışmadı",
        "evidence": "Kanıt",
        "evidence_note": "Bu kararın dayandığı dosyalar ve sürümler. Aynı SHA-256 parmak izi aynı dosya demektir.",
        "ev_file_rules": "Kurallar",
        "ev_file_data": "Veri",
        "ev_file_model": "Model",
        "ev_file_production_model": "Canlıdaki model",
        "ev_file_train_data": "Eğitim verisi",
        "ev_file_test_data": "Test verisi",
        "ev_code": "Kod (git)",
        "ev_no_git": "git deposu değil",
        "ev_uncommitted": "commit edilmemiş değişiklikler var",
        "ev_missing": "bulunamadı",
        "ev_versions": "Sürümler",
        "ev_command": "Komut",
        "ev_changed": "Koşu sırasında değişti",
        "ev_error": "Toplanamadı",
        "calibration": "Kalibrasyon",
        "cal_note": "Her nokta bir olasılık aralığıdır. Kesikli çizgi üzerinde tahmin edilen olasılık gözlenen orana eşittir; "
        "çizginin üstünde model olasılığı düşük, altında yüksek tahmin eder.",
        "cal_predicted": "Ortalama tahmin olasılığı",
        "cal_observed": "Gözlenen pozitif oranı",
        "cal_perfect": "Mükemmel kalibrasyon",
        "cal_bin": "Olasılık aralığı",
        "cal_n": "Örnek",
        "glance": "Modele bir bakış",
        "summary": "Özet",
        "raw_details": "Ham detaylar (JSON)",
        "threshold": "Eşik",
        "viz_note": "Nokta: ölçülen değer. Çizgi: %95 güven aralığı. Taralı alan: eşiği geçemeyen bölge.",
        "viz_note_plain": "Nokta: ölçülen değer. Taralı alan: eşiği geçemeyen bölge.",
        "perf_title": "Eşiklere göre performans",
        "cost_title": "Karar eşiğine göre hata maliyeti",
        "cost_note": "Model, olasılığı eşiğin üstünde olan her satıra işlem yapsaydı satır başına ortalama maliyet.",
        "cost_x": "Karar eşiği",
        "cost_y": "Satır başı maliyet",
        "cost_current": "Kullanılan eşik",
        "cost_best": "En düşük maliyet",
        "act_none": "Hiçbir satıra işlem yapma",
        "act_all": "Her satıra işlem yap",
        "sum_perf": "{metric} {value}; eşiğin ({bound}) {margin} {side}. Güven aralığının kötümser ucu {low}.",
        "sum_perf_plain": "{metric} {value}; eşiğin ({bound}) {margin} {side}.",
        "above": "üzerinde", "below": "altında",
        "sum_segment": "En zayıf {what}: {label}, {metric} {value} (n={n}); eşik {bound}.",
        "sum_cost": "{threshold} eşiğinde hataların satır başı ortalama maliyeti {cost}; en iyi basit politikadan ({baseline}) {saving} daha ucuz.",
        "sum_cost_worse": "{threshold} eşiğinde satır başı maliyet {cost}; en iyi basit politikadan ({baseline}) ucuz değil.",
        "sum_cost_best": "Test setinde en düşük maliyetli eşik {best} (satır başı {best_cost}).",
        "sum_drift": "Train ile test arasındaki en büyük kayma: {column} (PSI {value}, sınır {limit}).",
        "sum_prod": "Canlıdaki modele göre {metric} değişimi {change} (%95 aralık {low} – {high}).",
        "sum_failed": "{n} kontrol başarısız: {names}.",
        "sum_not_run": "Veride engelleyici hatalar olduğu için model test edilmedi.",
        "segment": "segment", "period": "dönem",
    },
}


@dataclass
class TestResult:
    __test__ = False                 # keep pytest from collecting this class

    name: str
    nodeid: str
    stage: str                       # data_quality | business_rules | model_gate | other
    outcome: str                     # passed | failed | error | skipped
    severity: str = Severity.NO_GO.value
    message: str = ""
    duration_s: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.severity = Severity.parse(self.severity).value

    @property
    def is_failure(self) -> bool:
        return self.outcome in {"failed", "error"}


class DecisionEngine:
    def __init__(
        self,
        project_name: str = "aiml-project",
        output_dir: str | Path = "reports/gatekeeper",
        language: str = "en",
        formats: list[str] | tuple[str, ...] = ("json", "html"),
        keep_last: int = 0,
    ):
        self.project_name = project_name
        self.output_dir = Path(output_dir)
        self.language = language if language in TEXT else "en"
        unknown = [f for f in formats if f not in SUPPORTED_FORMATS]
        if unknown or not formats:
            raise ValueError(f"report.formats must be a non-empty subset of {SUPPORTED_FORMATS}, got {list(formats)}")
        self.formats = [f for f in SUPPORTED_FORMATS if f in formats]
        self.keep_last = max(int(keep_last), 0)
        self.results: list[TestResult] = []
        # Set by the pytest hooks when the run does not cover the whole gate
        self.partial_reasons: list[str] = []
        # Set by the pytest hooks: files, code and versions the decision was made on (shared/evidence.py)
        self.evidence: dict[str, Any] = {}

    def t(self, key: str) -> str:
        return TEXT[self.language].get(key, key)

    # ------------------------------------------------------------------ collect
    def add(self, result: TestResult) -> None:
        self.results.append(result)

    def mark_error(self, nodeid: str, message: str) -> None:
        """Turns the latest record of a test into an error (e.g. its teardown failed)."""
        for result in reversed(self.results):
            if result.nodeid == nodeid:
                result.outcome, result.severity = "error", Severity.NO_GO.value
                result.message = f"{message}; {result.message}" if result.message else message
                return
        name = nodeid.rsplit("::", 1)[-1]
        self.add(TestResult(name, nodeid, "other", "error", Severity.NO_GO.value, message))

    # ------------------------------------------------------------------ decide
    def decide(self) -> Decision:
        failures = [r for r in self.results if r.is_failure]
        if any(r.severity == Severity.NO_GO.value for r in failures):
            return Decision.NO_GO
        if failures:
            return Decision.CONDITIONAL_GO
        return Decision.GO

    def stage_decisions(self) -> dict[str, str]:
        """The decision of each stage on its own, in run order; "NOT RUN" when all its tests were skipped."""
        stages: dict[str, list[TestResult]] = {}
        for r in self.results:
            stages.setdefault(r.stage, []).append(r)
        out = {}
        for stage, results in stages.items():
            failures = [r for r in results if r.is_failure]
            if all(r.outcome == "skipped" for r in results):
                out[stage] = "NOT RUN"
            elif any(r.severity == Severity.NO_GO.value for r in failures):
                out[stage] = Decision.NO_GO.value
            else:
                out[stage] = Decision.CONDITIONAL_GO.value if failures else Decision.GO.value
        return out

    def exit_code(self) -> int:
        """0 = GO, 1 = NO-GO, 10 = CONDITIONAL GO."""
        return EXIT_CODES[self.decide()]

    def blocking_failures(self, stages: tuple[str, ...] | None = None) -> list[TestResult]:
        """Failed tests with NO-GO severity recorded so far, optionally limited to some stages."""
        return [
            r for r in self.results
            if r.is_failure and r.severity == Severity.NO_GO.value and (stages is None or r.stage in stages)
        ]

    @property
    def is_partial(self) -> bool:
        return bool(self.partial_reasons)

    def partial_note(self) -> str:
        return self.t("partial_note").format(reasons="; ".join(self.partial_reasons))

    def decision_label(self) -> str:
        return self.t(self.decide().value)

    def summary(self) -> dict[str, int]:
        counts = {"total": len(self.results), "passed": 0, "failed": 0, "error": 0, "skipped": 0}
        for r in self.results:
            counts[r.outcome] = counts.get(r.outcome, 0) + 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        failures = [r for r in self.results if r.is_failure]
        return {
            "project": self.project_name,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "decision": self.decide().value,          # always English: GO | CONDITIONAL GO | NO-GO
            "decision_label": self.decision_label(),  # in the report language
            "language": self.language,
            "partial_run": self.is_partial,
            "partial_reasons": list(self.partial_reasons),
            "partial_note": self.partial_note() if self.is_partial else "",
            "summary": self.summary(),
            "stages": self.stage_decisions(),
            "evidence": self.evidence,
            "blocking_failures": [asdict(r) for r in failures if r.severity == Severity.NO_GO.value],
            "conditional_failures": [asdict(r) for r in failures if r.severity == Severity.CONDITIONAL_GO.value],
            "skipped": [asdict(r) for r in self.results if r.outcome == "skipped"],
            "results": [asdict(r) for r in self.results],
        }

    # ------------------------------------------------------------------ report
    def write_reports(self) -> dict[str, Path]:
        """Writes latest_report.<fmt> for every format; returns {format: path}.

        With keep_last > 0, a timestamped copy is kept as well and only the newest
        keep_last runs are retained. Files of formats that are no longer selected
        are removed, so the folder only holds what the config asks for.

        A partial run writes partial_report.<fmt> instead and leaves latest_report.*,
        the timestamped copies and the run history untouched. A full run removes any
        partial_report.* left over from earlier partial runs.
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)
        data = self.to_dict()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        renderers = {
            "json": lambda: json.dumps(json_safe(data), ensure_ascii=False, indent=2, default=str, allow_nan=False),
            "md": lambda: self._to_markdown(data),
            "html": lambda: render_html(data, self.t, [] if self.is_partial else self._history(data, exclude=stamp)),
        }
        written: dict[str, Path] = {}
        prefix = "partial_report" if self.is_partial else "latest_report"
        for fmt in self.formats:
            text = renderers[fmt]()
            target = self.output_dir / f"{prefix}.{fmt}"
            target.write_text(text, encoding="utf-8")
            written[fmt] = target
            if self.keep_last and not self.is_partial:
                (self.output_dir / f"gatekeeper_report_{stamp}.{fmt}").write_text(text, encoding="utf-8")

        if self.is_partial:
            for fmt in SUPPORTED_FORMATS:
                if fmt not in self.formats:
                    (self.output_dir / f"partial_report.{fmt}").unlink(missing_ok=True)
        else:
            self._prune()
        return written

    def _stamped_files(self) -> dict[str, list[Path]]:
        """{timestamp: [files]} for timestamped reports in the output folder."""
        runs: dict[str, list[Path]] = {}
        for path in self.output_dir.iterdir():
            match = STAMPED.match(path.name)
            if match:
                runs.setdefault(match.group(1), []).append(path)
        return runs

    def _prune(self) -> None:
        for fmt in SUPPORTED_FORMATS:
            (self.output_dir / f"partial_report.{fmt}").unlink(missing_ok=True)
            if fmt not in self.formats:
                (self.output_dir / f"latest_report.{fmt}").unlink(missing_ok=True)
        runs = self._stamped_files()
        keep = set(sorted(runs)[-self.keep_last:]) if self.keep_last else set()
        for stamp, files in runs.items():
            for path in files:
                if stamp not in keep or path.suffix.lstrip(".") not in self.formats:
                    path.unlink(missing_ok=True)

    def _history(self, current: dict[str, Any], exclude: str) -> list[dict[str, Any]]:
        """Decisions of previous kept runs (oldest first) plus the current one, for the HTML timeline."""
        if not self.keep_last:
            return []
        runs = self._stamped_files()
        runs.pop(exclude, None)  # the current run is appended below
        history = []
        for stamp in sorted(runs)[-(self.keep_last - 1):] if self.keep_last > 1 else []:
            json_file = next((p for p in runs[stamp] if p.suffix == ".json"), None)
            if json_file is None:
                continue
            try:
                old = json.loads(json_file.read_text(encoding="utf-8"))
                history.append({"decision": old["decision"], "generated_at": old["generated_at"]})
            except (ValueError, KeyError):
                continue
        history.append({"decision": current["decision"], "generated_at": current["generated_at"]})
        return history

    def _to_markdown(self, data: dict[str, Any]) -> str:
        t = self.t
        icon = {"GO": "🟢", "CONDITIONAL GO": "🟡", "NO-GO": "🔴"}[data["decision"]]
        outcome_icon = {"passed": "✅", "failed": "❌", "error": "💥", "skipped": "⏭️"}
        s = data["summary"]
        lines = [
            f"# {t('title')} — {data['project']}",
            "",
            f"**{t('decision')}: {icon} {data['decision_label']}**"
            + (f" ({t('partial_run')})" if data.get("partial_run") else ""),
            "",
            *([f"> ⚠️ {data['partial_note']}", ""] if data.get("partial_run") else []),
            f"{t('generated')}: {data['generated_at']}",
            "",
            f"| {t('total')} | {t('passed')} | {t('failed')} | {t('error')} | {t('skipped')} |",
            "|---:|---:|---:|---:|---:|",
            f"| {s['total']} | {s['passed']} | {s['failed']} | {s['error']} | {s['skipped']} |",
            "",
        ]
        if data.get("stages"):
            lines.extend([f"## {t('stages')}", "", f"| {t('stage')} | {t('decision')} |", "|---|---|"])
            for stage, stage_decision in data["stages"].items():
                name = t(f"stage_{stage}") if t(f"stage_{stage}") != f"stage_{stage}" else stage
                lines.append(f"| {name} | {t('not_run') if stage_decision == 'NOT RUN' else t(stage_decision)} |")
            lines.append("")

        def section(title: str, items: list[dict[str, Any]]) -> None:
            if not items:
                return
            lines.extend([f"## {title}", ""])
            for r in items:
                lines.append(f"- **{r['name']}** (`{r['stage']}`) — {r['message'] or r['outcome']}")
            lines.append("")

        section(t("blocking"), data["blocking_failures"])
        section(t("conditional"), data["conditional_failures"])
        section(t("skipped_section"), data["skipped"])

        lines.extend(
            [
                f"## {t('all_results')}",
                "",
                f"| {t('stage')} | {t('test')} | {t('severity')} | {t('result')} | {t('duration')} |",
                "|---|---|---|---|---:|",
            ]
        )
        for r in data["results"]:
            lines.append(
                f"| {r['stage']} | {r['name']} | {t(r['severity'])} | "
                f"{outcome_icon.get(r['outcome'], '')} {t(r['outcome'])} | {r['duration_s']:.2f} |"
            )
        lines.append("")
        ev = data.get("evidence") or {}
        if ev:
            lines.extend([f"## {t('evidence')}", "", f"| | {t('evidence')} |", "|---|---|"])
            for row, value in evidence_rows(ev, t):
                lines.append(f"| {row} | {value} |")
            lines.append("")
        return "\n".join(lines)
