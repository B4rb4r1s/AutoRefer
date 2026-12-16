"""tsm_client.py — клиент TSM /diagnose (бриф §6): ЕДИНСТВЕННЫЙ источник метрики.

KGS не считает метрики и не знает про ROUGE/BERTScore — он шлёт TSM два текста и
profile_id, получает z, class (c1…c7) и Q. Контракт зафиксирован в
`modules/TSM/src/schemas.py` (DiagnoseRequest/DiagnoseResponse).

Два клиента с единой сигнатурой `diagnose(...)`:
- ``HttpTSMClient`` — реальный синхронный HTTP-вызов (httpx);
- ``DummyTSMClient`` — детерминированная заглушка для тестов цикла и демо
  без поднятого TSM/GPU (бриф §9). Никакой «настоящей» математики метрики
  в заглушке нет — это грубая монотонная имитация ради проверки логики.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Protocol

import httpx

from .schemas import RawMetrics, ZScores


@dataclass
class DiagnoseResult:
    """Разобранный ответ TSM /diagnose."""
    z: ZScores
    diag_class: str          # "c1".."c7"
    q: float
    metrics: Optional[RawMetrics] = None
    encoder: Optional[str] = None
    profile_revision: Optional[str] = None


class TSMError(RuntimeError):
    """Ошибка обращения к TSM (сеть / не-200 / неожиданный ответ)."""


class ProfileConflict(TSMError):
    """The observation is incompatible with the frozen series."""


class TSMClient(Protocol):
    """Единая сигнатура вызова диагностики (бриф §6)."""

    def diagnose(
        self,
        original_text: str,
        summary_text: str,
        profile_id: str,
        publication_id: Optional[int] = None,
        abstract_id: Optional[int] = None,
        target_words: Optional[int] = None,
        expected_encoder: Optional[str] = None,
        expected_revision: Optional[str] = None,
    ) -> DiagnoseResult: ...


def _parse_response(data: dict) -> DiagnoseResult:
    """Разбор JSON ответа TSM в DiagnoseResult (поле класса — `class`)."""
    try:
        z = ZScores(**data["z"])
        diag_class = data["class"]
        q = float(data["q"])
        metrics = RawMetrics(**data["metrics"]) if data.get("metrics") else None
    except (KeyError, TypeError, ValueError) as exc:
        raise TSMError(f"Неожиданный формат ответа TSM /diagnose: {data!r}") from exc
    return DiagnoseResult(z=z, diag_class=diag_class, q=q, metrics=metrics,
                          encoder=data.get("encoder"), profile_revision=data.get("profile_revision"))


class HttpTSMClient:
    """Синхронный HTTP-клиент TSM (бриф §6): POST {base_url}/diagnose."""

    def __init__(self, base_url: str, timeout_s: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def diagnose(
        self,
        original_text: str,
        summary_text: str,
        profile_id: str,
        publication_id: Optional[int] = None,
        abstract_id: Optional[int] = None,
        target_words: Optional[int] = None,
        expected_encoder: Optional[str] = None,
        expected_revision: Optional[str] = None,
    ) -> DiagnoseResult:
        payload = {
            "original_text": original_text,
            "summary_text": summary_text,
            "profile_id": profile_id,
        }
        # publication_id + abstract_id — только вместе (правило TSM). KGS обычно
        # шлёт их только на записи r* (best-so-far), а не на каждой итерации.
        if publication_id is not None and abstract_id is not None:
            payload["publication_id"] = publication_id
            payload["abstract_id"] = abstract_id
        # Целевая длина реферата (заданная оператором): TSM нормирует ось сжатия
        # относительно цели, а не корпусного среднего (иначе короткий реферат
        # при большой цели ошибочно классифицируется как «недостаточное сжатие»).
        if expected_encoder:
            payload["expected_encoder"] = expected_encoder
        if expected_revision:
            payload["expected_revision"] = expected_revision
        if target_words is not None:
            payload["target_words"] = target_words
        try:
            resp = httpx.post(
                f"{self.base_url}/diagnose", json=payload,
                timeout=httpx.Timeout(self.timeout_s, connect=min(5.0, self.timeout_s)),
            )
        except httpx.ReadTimeout as exc:
            raise TSMError(
                f"TSM /diagnose не ответил за {self.timeout_s:g} с; "
                f"профиль={profile_id!r}, адрес={self.base_url}"
            ) from exc
        except httpx.HTTPError as exc:
            raise TSMError(f"TSM недоступен ({self.base_url}): {exc}") from exc
        if resp.status_code == 409:
            raise ProfileConflict(f"Конфликт профиля {profile_id} (409): {resp.text[:300]}")
        if resp.status_code != 200:
            raise TSMError(
                f"TSM /diagnose вернул {resp.status_code}: {resp.text[:300]}"
            )
        try:
            result = _parse_response(resp.json())
        except ValueError as exc:
            raise TSMError("Некорректный JSON ответа TSM") from exc
        if expected_encoder and result.encoder != expected_encoder:
            raise ProfileConflict("TSM не подтвердил запрошенный энкодер")
        if expected_revision and result.profile_revision != expected_revision:
            raise ProfileConflict("TSM не подтвердил версию профиля")
        return result


def _tokens(text: str) -> list[str]:
    return [t.strip(".,;:!?()«»\"'—-").lower() for t in text.split() if t.strip()]


class DummyTSMClient:
    """Детерминированная заглушка /diagnose для тестов цикла и офлайн-демо.

    НЕ содержит реальной методики (та — в TSM). Грубо оценивает три оси по
    длине и пересечению токенов, нормирует по фиксированным (μ, σ), выдаёт
    класс приоритетной схемой c1…c7 и Q как гауссиану от |z|. Достаточно
    монотонна, чтобы политика реагировала предсказуемо.
    """

    # Ожидаемые (μ, σ) осей — подобраны так, чтобы «средний» реферат давал c1.
    MU_COMP, SG_COMP = 0.15, 0.07     # доля длины реферата от оригинала
    MU_LEX, SG_LEX = 0.45, 0.20       # доля слов реферата, встречающихся в оригинале
    MU_SEM, SG_SEM = 0.20, 0.10       # жаккар уникальных токенов

    def diagnose(
        self,
        original_text: str,
        summary_text: str,
        profile_id: str,
        publication_id: Optional[int] = None,
        abstract_id: Optional[int] = None,
        target_words: Optional[int] = None,
        expected_encoder: Optional[str] = None,
        expected_revision: Optional[str] = None,
    ) -> DiagnoseResult:
        if expected_encoder and expected_encoder != "dummy":
            raise ProfileConflict("Включена заглушка TSM, запрошен рабочий энкодер")
        orig = _tokens(original_text)
        summ = _tokens(summary_text)
        n_orig = max(len(orig), 1)
        n_summ = max(len(summ), 1)
        so, ss = set(orig), set(summ)

        comp = len(summ) / n_orig
        lex = len(ss & so) / max(len(ss), 1)
        jac = len(ss & so) / max(len(ss | so), 1)

        # Как в TSM: при заданной цели ось сжатия нормируется относительно неё
        # (цель/длина оригинала), иначе — от фиксированного «корпусного» среднего.
        mu_comp = self.MU_COMP if target_words is None else target_words / n_orig
        z_comp = (comp - mu_comp) / self.SG_COMP
        z_lex = (lex - self.MU_LEX) / self.SG_LEX
        z_sem = (jac - self.MU_SEM) / self.SG_SEM

        diag_class = self._classify(z_lex, z_sem, z_comp)
        q = math.exp(-(z_lex ** 2 + z_sem ** 2 + z_comp ** 2) / 6.0)

        return DiagnoseResult(
            encoder="dummy", z=ZScores(lex=z_lex, sem=z_sem, comp=z_comp),
            diag_class=diag_class,
            q=min(1.0, max(0.0, q)),
            metrics=RawMetrics(lex=lex, sem=jac, comp=comp),
        )

    @staticmethod
    def _classify(z_lex: float, z_sem: float, z_comp: float) -> str:
        # Приоритет как в TSM/старом classify: comp → sem_lo → lex → sem_hi → c1.
        if z_comp > 2.0:
            return "c5"      # избыточная длина
        if z_comp < -2.0:
            return "c6"      # недостаточная длина
        if z_sem < -1.5:
            return "c3"      # семантическая неполнота
        if z_lex > 1.5:
            return "c2"      # избыточное копирование
        if z_lex < -1.5:
            return "c4"      # лексическая неполнота
        if z_sem > 1.5:
            return "c7"      # семантический выброс
        return "c1"          # целевая зона


def build_tsm_client(settings) -> TSMClient:
    """Фабрика клиента по настройкам: заглушка для офлайн-режима, иначе HTTP."""
    if settings.tsm_dummy:
        return DummyTSMClient()
    return HttpTSMClient(settings.tsm_url, settings.tsm_timeout_s)
