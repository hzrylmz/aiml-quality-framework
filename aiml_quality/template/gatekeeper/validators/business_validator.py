"""Pandas ile özel / çapraz kolon iş kuralları.

İki kural tipi desteklenir:
    expression : DataFrame.eval ifadesi; her satır için True olmalı.
                 'when' verilirse kural sadece o koşulu sağlayan satırlara uygulanır.
    custom     : @BusinessValidator.register ile kayıtlı Python fonksiyonu.

Yeni özel kural eklemek için:

    @BusinessValidator.register("my_rule")
    def my_rule(df, **params) -> pd.Series | tuple[bool, str]:
        ...

    - pd.Series (bool) döndürürse: False olan satırlar ihlal sayılır.
    - (bool, mesaj) döndürürse: tablo seviyesinde geçti/kaldı kararıdır.
"""

from __future__ import annotations

from typing import Any, Callable

import pandas as pd

from gatekeeper.validators.result import ValidationResult

RuleFn = Callable[..., "pd.Series | tuple[bool, str]"]


class BusinessValidator:
    _registry: dict[str, RuleFn] = {}

    def __init__(self, df: pd.DataFrame):
        self.df = df

    # ------------------------------------------------------------- kayıt
    @classmethod
    def register(cls, name: str) -> Callable[[RuleFn], RuleFn]:
        def decorator(fn: RuleFn) -> RuleFn:
            cls._registry[name] = fn
            return fn

        return decorator

    @classmethod
    def available_rules(cls) -> list[str]:
        return sorted(cls._registry)

    # ------------------------------------------------------------- çalıştırma
    def validate_rule(self, rule: dict[str, Any]) -> ValidationResult:
        rule_type = rule.get("type", "expression")
        if rule_type == "expression":
            outcome = self._run_expression(rule)
        elif rule_type == "custom":
            fn = self._registry.get(rule["function"])
            if fn is None:
                raise ValueError(
                    f"Kayıtlı olmayan custom kural: {rule['function']!r}. "
                    f"Mevcut: {self.available_rules()}"
                )
            outcome = fn(self.df, **(rule.get("params") or {}))
        else:
            raise ValueError(f"Bilinmeyen kural tipi: {rule_type!r}")

        if isinstance(outcome, tuple):
            success, message = outcome
            return ValidationResult(rule["name"], bool(success), rule.get("severity", "NO-GO"), message)

        return self._from_mask(rule, outcome)

    def _run_expression(self, rule: dict[str, Any]) -> pd.Series:
        df = self.df
        if rule.get("when"):
            df = df[df.eval(rule["when"])]
        mask = df.eval(rule["rule"])
        if not isinstance(mask, pd.Series) or mask.dtype != bool:
            raise ValueError(f"'{rule['rule']}' ifadesi satır bazlı True/False üretmeli.")
        return mask

    def _from_mask(self, rule: dict[str, Any], mask: pd.Series) -> ValidationResult:
        mask = mask.fillna(False).astype(bool)
        checked = int(mask.size)
        violations = int((~mask).sum())
        ratio = violations / checked if checked else 0.0
        allowed = float(rule.get("max_violation_ratio", 0.0))
        success = ratio <= allowed
        sample_idx = mask[~mask].index[:5].tolist()
        message = (
            f"{violations}/{checked} satır ihlal (%{ratio * 100:.2f}, izin verilen %{allowed * 100:.2f})"
            + ("" if success else f"; örnek index: {sample_idx}")
        )
        return ValidationResult(
            name=rule["name"],
            success=success,
            severity=rule.get("severity", "NO-GO"),
            message=message,
            details={
                "checked_rows": checked,
                "violations": violations,
                "violation_ratio": round(ratio, 6),
                "max_violation_ratio": allowed,
                "sample_violation_index": [str(i) for i in sample_idx],
            },
        )


# ====================================================================
# Hazır custom kurallar — kendi kurallarınızı buraya ekleyin
# ====================================================================


@BusinessValidator.register("no_future_dates")
def no_future_dates(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    """Belirtilen tarih kolonlarında bugünden ileri tarih olmamalı."""
    now = pd.Timestamp.now(tz=None)
    mask = pd.Series(True, index=df.index)
    for col in columns:
        values = pd.to_datetime(df[col], errors="coerce")
        if values.dt.tz is not None:
            values = values.dt.tz_localize(None)
        mask &= values.isna() | (values <= now)
    return mask


@BusinessValidator.register("min_class_ratio")
def min_class_ratio(df: pd.DataFrame, column: str, min_ratio: float) -> tuple[bool, str]:
    """Hedef değişkende her sınıf en az min_ratio oranında olmalı (dengesizlik kontrolü)."""
    dist = df[column].value_counts(normalize=True)
    worst_class, worst_ratio = dist.idxmin(), float(dist.min())
    success = worst_ratio >= min_ratio
    return success, (
        f"En az temsil edilen sınıf '{worst_class}': %{worst_ratio * 100:.2f} "
        f"(minimum %{min_ratio * 100:.2f})"
    )
