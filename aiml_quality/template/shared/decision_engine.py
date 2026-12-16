"""GO / CONDITIONAL GO / NO-GO decision engine.

Collects test results, makes the final decision based on severity and
writes JSON + Markdown reports.

Decision logic:
    * At least one failed (failed / error) test with severity NO-GO -> NO-GO
    * Only CONDITIONAL GO failures                                  -> CONDITIONAL GO
    * No failures                                                   -> GO
    * SKIPPED tests do not affect the decision; they are listed as notes.
    * Failed tests without a severity are treated as NO-GO (fail safe).

Report language: "en" (default) or "tr" (configs/gatekeeper_rules.yaml -> report.language).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any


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
        "severity": "Severity",
        "result": "Sonuç",
        "duration": "Süre (s)",
        "terminal_title": "GATEKEEPER KARARI",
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
    ):
        self.project_name = project_name
        self.output_dir = Path(output_dir)
        self.language = language if language in TEXT else "en"
        self.results: list[TestResult] = []

    def t(self, key: str) -> str:
        return TEXT[self.language].get(key, key)

    # ------------------------------------------------------------------ collect
    def add(self, result: TestResult) -> None:
        self.results.append(result)

    # ------------------------------------------------------------------ decide
    def decide(self) -> Decision:
        failures = [r for r in self.results if r.is_failure]
        if any(r.severity == Severity.NO_GO.value for r in failures):
            return Decision.NO_GO
        if failures:
            return Decision.CONDITIONAL_GO
        return Decision.GO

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
            "summary": self.summary(),
            "blocking_failures": [asdict(r) for r in failures if r.severity == Severity.NO_GO.value],
            "conditional_failures": [asdict(r) for r in failures if r.severity == Severity.CONDITIONAL_GO.value],
            "skipped": [asdict(r) for r in self.results if r.outcome == "skipped"],
            "results": [asdict(r) for r in self.results],
        }

    # ------------------------------------------------------------------ report
    def write_reports(self) -> tuple[Path, Path]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        data = self.to_dict()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        json_text = json.dumps(data, ensure_ascii=False, indent=2, default=str)
        md_text = self._to_markdown(data)

        json_path = self.output_dir / f"gatekeeper_report_{stamp}.json"
        md_path = self.output_dir / f"gatekeeper_report_{stamp}.md"
        for path, text in [
            (json_path, json_text),
            (md_path, md_text),
            (self.output_dir / "latest_report.json", json_text),
            (self.output_dir / "latest_report.md", md_text),
        ]:
            path.write_text(text, encoding="utf-8")
        return json_path, md_path

    def _to_markdown(self, data: dict[str, Any]) -> str:
        t = self.t
        icon = {"GO": "🟢", "CONDITIONAL GO": "🟡", "NO-GO": "🔴"}[data["decision"]]
        outcome_icon = {"passed": "✅", "failed": "❌", "error": "💥", "skipped": "⏭️"}
        s = data["summary"]
        lines = [
            f"# {t('title')} — {data['project']}",
            "",
            f"**{t('decision')}: {icon} {data['decision_label']}**",
            "",
            f"{t('generated')}: {data['generated_at']}",
            "",
            f"| {t('total')} | {t('passed')} | {t('failed')} | {t('error')} | {t('skipped')} |",
            "|---:|---:|---:|---:|---:|",
            f"| {s['total']} | {s['passed']} | {s['failed']} | {s['error']} | {s['skipped']} |",
            "",
        ]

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
        return "\n".join(lines)
