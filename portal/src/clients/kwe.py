"""kwe.py — клиент KWE (канон kwe:8008): извлечение ключевых терминов.

Контракт — modules/KWE/docs/api/kwe.openapi.json:
- ``POST /extract`` {text, method, top_k, params} → ExtractionOutput
  {keywords: [{surface_form, normalized_surface_form, canonical_lemma_form,
  score, …}], processing_meta};
- ``GET /methods`` → {methods: [{name, title, available, params, …}], default}.

Portal передаёт в KGS ``normalized_surface_form`` по убыванию score
(решение Gate); surface/lemmas сохраняются для записи в БД и отображения.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Optional

from .base import BaseHttpClient, UpstreamError


@dataclass
class Term:
    """Извлечённый термин в объёме, нужном порталу."""
    surface: str            # как в тексте (surface_form)
    normalized: str         # нормализованная форма (normalized_surface_form)
    lemmas: list[str]       # canonical_lemma_form
    score: float            # оценка [0, 1]


class HttpKWEClient(BaseHttpClient):
    service = "KWE"

    def health(self) -> dict:
        return self._get("/health")

    def methods(self) -> dict:
        """Перечень методов извлечения с доступностью и параметрами."""
        return self._get("/methods")

    def extract(
        self,
        text: str,
        method: str = "dep_tree",
        top_k: Optional[int] = None,
        params: Optional[dict] = None,
        doc_id: Optional[str] = None,
    ) -> list[Term]:
        payload: dict = {"text": text, "method": method}
        if top_k is not None:
            payload["top_k"] = top_k
        if params:
            payload["params"] = params
        if doc_id is not None:
            payload["doc_id"] = doc_id
        data = self._post("/extract", payload)
        try:
            return [
                Term(
                    surface=kw["surface_form"],
                    normalized=kw["normalized_surface_form"],
                    lemmas=list(kw.get("canonical_lemma_form") or []),
                    score=float(kw["score"]),
                )
                for kw in data["keywords"]
            ]
        except (KeyError, TypeError, ValueError) as exc:
            raise UpstreamError(
                self.service, f"неожиданный формат ответа /extract: {exc}"
            ) from exc


class DummyKWEClient:
    """Детерминированная заглушка: топ частотных «длинных» слов текста.

    Никакой реальной методики (та — в KWE): только правдоподобная форма
    результата для проверки UX и оркестрации без поднятого сервиса.
    """

    def health(self) -> dict:
        return {"status": "ok", "models_loaded": True, "dummy": True}

    def methods(self) -> dict:
        return {
            "methods": [{
                "name": "dep_tree", "title": "dep_tree (dummy)",
                "description": "заглушка портала", "available": True,
                "unavailable_reason": None, "default": True, "params": [],
            }],
            "default": "dep_tree",
        }

    def extract(self, text, method="dep_tree", top_k=None, params=None,
                doc_id=None) -> list[Term]:
        words = re.findall(r"[а-яёa-z]{5,}", text.lower())
        top = Counter(words).most_common(top_k or 15)
        n = max(len(top), 1)
        return [
            Term(surface=w, normalized=w, lemmas=[w],
                 score=round(1.0 - i / n, 4))
            for i, (w, _) in enumerate(top)
        ]


def build_kwe_client(settings, transport=None):
    """Фабрика по настройкам: заглушка при PORTAL_KWE_DUMMY, иначе HTTP."""
    if settings.kwe_dummy:
        return DummyKWEClient()
    return HttpKWEClient(settings.kwe_url, settings.kwe_timeout_s, transport)
