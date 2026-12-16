"""GO / KOŞULLU GO / NO-GO karar motoru.

Test sonuçlarını toplar, severity'ye göre nihai kararı verir ve
JSON + Markdown rapor üretir.

Karar mantığı:
    * Başarısız (failed / error) ve severity=NO-GO olan en az bir test -> NO-GO
    * Sadece KOŞULLU GO severity'li başarısız testler                    -> KOŞULLU GO
    * Hiç başarısız test yok                                              -> GO
    * SKIPPED testler kararı etkilemez, raporda not olarak listelenir.
    * Severity tanımsız başarısız testler güvenli tarafta NO-GO sayılır.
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
    CONDITIONAL_GO = "KOŞULLU GO"

    @classmethod
    def parse(cls, value: str | None) -> "Severity":
        if value is None:
            return cls.NO_GO
        normalized = str(value).strip().upper().replace("_", " ").replace("-", " ")
        if normalized in {"KOŞULLU GO", "KOSULLU GO", "CONDITIONAL GO", "CONDITIONAL"}:
            return cls.CONDITIONAL_GO
        if normalized in {"NO GO", "NOGO"}:
            return cls.NO_GO
        raise ValueError(f"Geçersiz severity: {value!r} (NO-GO veya KOŞULLU GO olmalı)")


class Decision(str, Enum):
    GO = "GO"
    CONDITIONAL_GO = "KOŞULLU GO"
    NO_GO = "NO-GO"


@dataclass
class TestResult:
    __test__ = False                 # pytest bu sınıfı test olarak toplamasın

    name: str
    nodeid: str
    stage: str                       # data_quality | business_rules | model_gate | other
    outcome: str                     # passed | failed | error | skipped
    severity: str = Severity.NO_GO.value
    message: str = ""
    duration_s: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def is_failure(self) -> bool:
        return self.outcome in {"failed", "error"}


class DecisionEngine:
    def __init__(self, project_name: str = "aiml-project", output_dir: str | Path = "reports/gatekeeper"):
        self.project_name = project_name
        self.output_dir = Path(output_dir)
        self.results: list[TestResult] = []

    # ------------------------------------------------------------------ toplama
    def add(self, result: TestResult) -> None:
        self.results.append(result)

    # ------------------------------------------------------------------ karar
    def decide(self) -> Decision:
        failures = [r for r in self.results if r.is_failure]
        if any(Severity.parse(r.severity) is Severity.NO_GO for r in failures):
            return Decision.NO_GO
        if failures:
            return Decision.CONDITIONAL_GO
        return Decision.GO

    def summary(self) -> dict[str, int]:
        counts = {"total": len(self.results), "passed": 0, "failed": 0, "error": 0, "skipped": 0}
        for r in self.results:
            counts[r.outcome] = counts.get(r.outcome, 0) + 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        decision = self.decide()
        failures = [r for r in self.results if r.is_failure]
        return {
            "project": self.project_name,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "decision": decision.value,
            "summary": self.summary(),
            "blocking_failures": [asdict(r) for r in failures if Severity.parse(r.severity) is Severity.NO_GO],
            "conditional_failures": [
                asdict(r) for r in failures if Severity.parse(r.severity) is Severity.CONDITIONAL_GO
            ],
            "skipped": [asdict(r) for r in self.results if r.outcome == "skipped"],
            "results": [asdict(r) for r in self.results],
        }

    # ------------------------------------------------------------------ rapor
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

    @staticmethod
    def _to_markdown(data: dict[str, Any]) -> str:
        icon = {"GO": "🟢", "KOŞULLU GO": "🟡", "NO-GO": "🔴"}[data["decision"]]
        outcome_icon = {"passed": "✅", "failed": "❌", "error": "💥", "skipped": "⏭️"}
        s = data["summary"]
        lines = [
            f"# Gatekeeper Karar Raporu — {data['project']}",
            "",
            f"**Karar: {icon} {data['decision']}**",
            "",
            f"Oluşturulma: {data['generated_at']}",
            "",
            "| Toplam | Başarılı | Başarısız | Hata | Atlanan |",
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

        section("🔴 Engelleyici ihlaller (NO-GO)", data["blocking_failures"])
        section("🟡 Koşullu ihlaller (KOŞULLU GO)", data["conditional_failures"])
        section("⏭️ Atlanan testler (karara etki etmez)", data["skipped"])

        lines.extend(["## Tüm sonuçlar", "", "| Aşama | Test | Severity | Sonuç | Süre (s) |", "|---|---|---|---|---:|"])
        for r in data["results"]:
            lines.append(
                f"| {r['stage']} | {r['name']} | {r['severity']} | "
                f"{outcome_icon.get(r['outcome'], '')} {r['outcome']} | {r['duration_s']:.2f} |"
            )
        lines.append("")
        return "\n".join(lines)
