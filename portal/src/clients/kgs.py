"""kgs.py — клиент KGS (kgs:8010): реферирование (одно- и итерационное).

Контракт — modules/KGS/docs/api/kgs.openapi.json:
- ``POST /summarize`` — однопроходная генерация → {summary, class, q, z,
  model, [abstract_id]};
- ``POST /iterate`` — итерационный цикл (KGS внутри зовёт TSM /diagnose)
  → {best_summary, best_q, best_iteration, total_iterations, reached_target,
  stop_reason, trajectory, resolved, model, [abstract_id, trajectory_file]};
- ``GET /models?backend=`` / ``POST /load_model`` — перечень/загрузка модели;
- ``GET /registries`` — id инструкций ι и форматов f; ``GET /deps``.

Термины K portal передаёт готовым списком строк (KGS сам KWE не зовёт);
mode-пресет E1–E5 в KGS НЕ передаём — portal шлёт три явных флага
(use_keywords / use_feedback / revise), разрешённые на своей стороне.
Ответы возвращаются словарями как есть: их состав — собственность KGS,
результат целиком ложится в portal_runs.result.
"""

from __future__ import annotations

from typing import Optional

from .base import BaseHttpClient


def _drop_none(payload: dict) -> dict:
    return {k: v for k, v in payload.items() if v is not None}


class HttpKGSClient(BaseHttpClient):
    service = "KGS"

    def isolated(self, operation: str, payload: dict) -> dict:
        return self._post("/isolated/" + operation, payload)

    def health(self) -> dict:
        return self._get("/health")

    def deps(self) -> dict:
        return self._get("/deps")

    def models(self, backend: Optional[str] = None) -> dict:
        return self._get("/models", params={"backend": backend} if backend else None)

    def registries(self) -> dict:
        return self._get("/registries")

    def load_model(self, model: str, backend: Optional[str] = None) -> dict:
        return self._post("/load_model", _drop_none({"model": model, "backend": backend}))

    def summarize(
        self,
        original_text: str,
        keywords: list[str],
        profile_id: Optional[str] = None,
        theta: Optional[dict] = None,
        model: Optional[str] = None,
        backend: Optional[str] = None,
        think: Optional[bool] = None,
        num_ctx: Optional[int] = None,
        lang: str = "ru",
        publication_id: Optional[int] = None,
        aspect: Optional[str] = None,
        prompts: Optional[dict] = None,
        expected_encoder: Optional[str] = None, expected_revision: Optional[str] = None,
        selection_strategy: Optional[str] = None,
        max_generation_requests: Optional[int] = None,
        seed: Optional[int] = None, repeat: Optional[int] = None,
    ) -> dict:
        return self._post("/summarize", _drop_none({
            "original_text": original_text,
            "selection_strategy": selection_strategy,
            "max_generation_requests": max_generation_requests,
            "seed": seed, "repeat": repeat,
            "keywords": keywords,
            "profile_id": profile_id, "expected_encoder": expected_encoder,
            "expected_revision": expected_revision,
            "theta": theta,
            "model": model,
            "backend": backend,
            "think": think,
            "num_ctx": num_ctx,
            "lang": lang,
            "publication_id": publication_id,
            "aspect": aspect,
            "prompts": prompts,
        }))

    def iterate(
        self,
        original_text: str,
        keywords: list[str],
        profile_id: Optional[str] = None,
        use_keywords: Optional[bool] = None,
        use_feedback: Optional[bool] = None,
        revise: Optional[bool] = None,
        theta0: Optional[dict] = None,
        t_max: Optional[int] = None,
        model: Optional[str] = None,
        backend: Optional[str] = None,
        think: Optional[bool] = None,
        num_ctx: Optional[int] = None,
        lang: str = "ru",
        publication_id: Optional[int] = None,
        aspect: Optional[str] = None,
        prompts: Optional[dict] = None,
        expected_encoder: Optional[str] = None, expected_revision: Optional[str] = None,
        selection_strategy: Optional[str] = None,
        max_generation_requests: Optional[int] = None,
        seed: Optional[int] = None, repeat: Optional[int] = None,
    ) -> dict:
        return self._post("/iterate", _drop_none({
            "original_text": original_text,
            "selection_strategy": selection_strategy,
            "max_generation_requests": max_generation_requests,
            "seed": seed, "repeat": repeat,
            "keywords": keywords,
            "profile_id": profile_id, "expected_encoder": expected_encoder,
            "expected_revision": expected_revision,
            "use_keywords": use_keywords,
            "use_feedback": use_feedback,
            "revise": revise,
            "theta0": theta0,
            "t_max": t_max,
            "model": model,
            "backend": backend,
            "think": think,
            "num_ctx": num_ctx,
            "lang": lang,
            "publication_id": publication_id,
            "aspect": aspect,
            "prompts": prompts,
        }))


def _dummy_summary(text: str, words: int = 40) -> str:
    toks = text.split()
    return " ".join(toks[:words]) + ("…" if len(toks) > words else "")


_DUMMY_Z = {"lex": 0.1, "sem": -0.2, "comp": 0.05}


class DummyKGSClient:
    """Детерминированная заглушка KGS: первые N слов текста как «реферат».

    Формы ответов повторяют контракт KGS, чтобы UI и оркестратор можно было
    проверять без сервиса и GPU.
    """

    def health(self) -> dict:
        return {"status": "ok", "backend": "dummy", "model": "dummy",
                "dummy": True, "tsm_url": "", "db": "off"}

    def deps(self) -> dict:
        return {"tsm": {"available": True}, "kwe": {"available": True},
                "backends": ["dummy"]}

    def models(self, backend=None) -> dict:
        # Форма как у реального KGS: models — список объектов ModelInfo.
        return {"default": "dummy-model",
                "models": [{"id": "dummy-model", "loaded": True,
                            "backend": backend or "dummy"}]}

    def registries(self) -> dict:
        return {
            "instructions": ["INSTR_NEUTRAL", "INSTR_FOCUS_KEYWORDS"],
            "formats": ["FMT_LIST", "FMT_NONE"],
        }

    def load_model(self, model, backend=None) -> dict:
        return {"status": "ok", "model": model, "backend": backend or "dummy"}

    def summarize(self, original_text, keywords, profile_id=None, theta=None,
                    model=None, backend=None, think=None, num_ctx=None,
                    lang="ru", publication_id=None, aspect=None, prompts=None, expected_encoder=None, **options) -> dict:
        diag = (None, None, None) if lang == "en" else ("c1", 0.9, dict(_DUMMY_Z))
        return {
            "summary": _dummy_summary(original_text),
            "class": diag[0], "q": diag[1], "z": diag[2],
            "model": model or "dummy-model",
            "abstract_id": None,
        }

    def iterate(self, original_text, keywords, profile_id=None, use_keywords=None,
                use_feedback=None, revise=None, theta0=None, t_max=None,
                model=None, backend=None, think=None, num_ctx=None,
                lang="ru", publication_id=None, aspect=None, prompts=None, expected_encoder=None, **options) -> dict:
        theta = {"instruction": "INSTR_NEUTRAL", "fmt": "FMT_LIST",
                 "k": 15, "temperature": 0.3, "target_words": None}
        record = {
            "iteration": 0, "theta": theta,
            "summary_text": _dummy_summary(original_text),
            "z": dict(_DUMMY_Z), "class": "c1", "q": 0.9,
            "action": "stop", "seconds": 0.01,
            "gen_seconds": 0.005, "diag_seconds": 0.005,
        }
        return {
            "selection_strategy": options.get("selection_strategy", "R0"),
            "policy_version": "dummy", "selected_iteration": 0,
            "selected_summary": record["summary_text"], "selected_q": 0.9,
            "selected_class": "c1", "last_class": "c1", "ever_reached_target": True,
            "best_summary": record["summary_text"],
            "best_q": 0.9, "best_iteration": 0, "total_iterations": 1,
            "reached_target": True, "stop_reason": "class_c1",
            "trajectory": [record],
            "resolved": {
                "use_keywords": bool(use_keywords) if use_keywords is not None else True,
                "use_feedback": bool(use_feedback) if use_feedback is not None else True,
                "revise": bool(revise) if revise is not None else False,
                "t_max": t_max or 1,
                "think": think,
                "num_ctx": num_ctx,
                **({"prompts": prompts} if prompts else {}),
            },
            "model": model or "dummy-model",
            "abstract_id": None, "trajectory_file": None,
        }


def build_kgs_client(settings, transport=None):
    """Фабрика по настройкам: заглушка при PORTAL_KGS_DUMMY, иначе HTTP."""
    if settings.kgs_dummy:
        return DummyKGSClient()
    return HttpKGSClient(settings.kgs_url, settings.kgs_timeout_s, transport)
