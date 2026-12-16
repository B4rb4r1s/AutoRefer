"""tsm.py — клиент TSM (tsm:8020): калибровка и перечень профилей.

Контракт — modules/TSM/docs/api/tsm.openapi.json:
- ``POST /calibrate`` — калибровка на парах «оригинал–авторский реферат»
  (выборка по source/tag внутри TSM) → {profile_id, corpus_size,
  outliers_removed, method, normality_p};
- ``GET /profiles`` → [ProfileSummary]; ``GET /profiles/{id}`` → полный профиль.

Диагностику ``/diagnose`` portal НЕ зовёт — её зовёт KGS внутри цикла
(бриф §2). Параметры калибровки передаются словарём КАК ЕСТЬ: владелец
контракта — TSM, portal поля не дублирует и не валидирует.
"""

from __future__ import annotations

from .base import BaseHttpClient, UpstreamError


class HttpTSMClient(BaseHttpClient):
    service = "TSM"

    def health(self) -> dict:
        return self._get("/health")

    def profiles(self) -> list[dict]:
        return self._get("/profiles")

    def profile(self, profile_id: str) -> dict:
        return self._get(f"/profiles/{profile_id}")

    def profile_settings(self) -> dict:
        return self._get("/profile-settings")

    def edit_profile_settings(self, action: str, value: str) -> dict:
        return self._request("POST", "/profile-settings", params={"action": action, "value": value})

    def calibrate(self, params: dict) -> dict:
        """Запуск калибровки; вызов синхронный и ДОЛГИЙ (BERTScore по корпусу).

        Вызывать только из фоновой задачи с большим таймаутом клиента.
        """
        return self._post("/calibrate", params)

    def analyze_validation(self, payload: dict) -> dict:
        """Экспертная валидация (§4.3.4): согласие экспертов и корреляции.

        Всю статистику считает TSM — portal лишь передаёт выборку и оценки.
        Метрики TSM берёт из БД сам, повторного BERTScore нет, поэтому вызов
        быстрый (в отличие от калибровки).
        """
        return self._post("/validation/analyze", payload)

    def analyze_ranking(self, payload: dict) -> dict:
        """Анализ ранжирования (§4.3.4): согласие экспертов (W) и порядок метрик."""
        return self._post("/validation/analyze-ranking", payload)


class DummyTSMClient:
    """Заглушка TSM: один готовый профиль, «мгновенная» калибровка."""

    _PROFILE = {
        "profile_id": "dummy-profile",
        "label": "заглушка портала",
        "is_default": True, "encoder_local": True,
        "created_at": "2026-01-01T00:00:00",
        "encoder": "dummy",
        "corpus_size": 42,
    }

    def health(self) -> dict:
        return {"status": "ok", "profiles_count": 1, "db": "off"}

    def profiles(self) -> list[dict]:
        return [dict(self._PROFILE)]

    def profile(self, profile_id: str) -> dict:
        return dict(self._PROFILE, profile_id=profile_id)

    def profile_settings(self) -> dict:
        return {"configured_encoder": "dummy", "environment_encoder": "dummy", "default_encoder": None,
                "encoders": ["dummy"], "local_encoders": ["dummy"],
                "missing_encoders": [], "issues": {},
                "default_profile": "dummy-profile"}

    def edit_profile_settings(self, action: str, value: str) -> dict:
        raise UpstreamError("TSM", "Управление профилями требует работающего TSM")

    def calibrate(self, params: dict) -> dict:
        return {
            "profile_id": "dummy-profile",
            "corpus_size": 42,
            "outliers_removed": 0,
            "method": "dummy",
            "normality_p": {},
        }

    def analyze_validation(self, payload: dict) -> dict:
        """Заглушка анализа: форма ответа без реальной статистики."""
        return {
            "profile_id": payload.get("profile_id"),
            "scope": payload.get("scope", "core"),
            "agreement": [], "correlations": {"cells": [], "comparisons": []},
            "defects": {"rows": [], "defects": []},
            "n_items_total": len(payload.get("items") or []),
            "n_items_correlated": 0,
            "experts": payload.get("experts") or [],
            "notes": ["заглушка портала — статистика не считалась"],
        }

    def analyze_ranking(self, payload: dict) -> dict:
        """Заглушка анализа ранжирования: форма ответа без статистики."""
        docs = payload.get("documents") or []
        return {
            "kind": "ranking", "profile_id": payload.get("profile_id"),
            "n_documents": len(docs), "n_documents_ranked": 0,
            "experts": [], "agreement": {"kendall_w_mean": None, "n_documents": 0},
            "metrics": [], "notes": ["заглушка портала — статистика не считалась"],
        }


def build_tsm_client(settings, transport=None):
    """Фабрика по настройкам: заглушка при PORTAL_TSM_DUMMY, иначе HTTP."""
    if settings.tsm_dummy:
        return DummyTSMClient()
    return HttpTSMClient(settings.tsm_url, settings.tsm_timeout_s, transport)
