"""Исполнители прогонов.

DummyExecutor — детерминированный синтетический исполнитель (CPU, без GPU/БД):
отражает влияние факторов (КС, ОС, ревизия) на качество и порождает траекторию,
чтобы валидировать движок и графики Главы 4 на заглушке. Реальный HTTP-исполнитель
(KWE/KGS-сервисы) — отдельно, поднимается автором на сервере.
"""
from __future__ import annotations

import hashlib
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from experiments.runner.corpus import CorpusDoc
from experiments.runner.grid import RunSpec

# Коды классов c1..c7 (зеркало KGS/src/diagnostics.CLASS_CODES — без импорта KGS,
# чтобы движок не зависел от модулей; канон подтверждён автором).
CLASS_CODES = {
    1: "c1_balanced", 2: "c2_copying", 3: "c3_sem_incomplete",
    4: "c4_lex_incomplete", 5: "c5_comp_redundant", 6: "c6_comp_incomplete",
    7: "c7_sem_redundant",
}


@dataclass
class RunResult:
    run_hash: str
    mode: str
    model: str
    keyword_source: str
    doc_id: str
    summary: str
    lex_score: float
    sem_score: float
    comp_ratio: float
    z_lex: float
    z_sem: float
    z_comp: float
    diagnostic_class: int
    class_code: str
    q_inf: float
    n_iterations: int
    reached_target: bool
    stop_reason: str
    total_time_s: float
    trajectory: list[dict[str, Any]] = field(default_factory=list)
    executor: str = "dummy"
    created_at: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _rng(*parts: str) -> random.Random:
    seed = int(hashlib.sha1("|".join(parts).encode()).hexdigest()[:8], 16)
    return random.Random(seed)


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


class DummyExecutor:
    """Синтетический исполнитель: детерминирован по (run_hash, doc_id, seed)."""

    name = "dummy"

    def run(self, spec: RunSpec, doc: CorpusDoc) -> RunResult:
        t0 = time.time()
        rng = _rng(spec.run_hash, doc.doc_id, str(spec.seed))

        # Базовое качество + вклад факторов (для дифференциации E1–E5).
        q = 0.45
        q += 0.10 if spec.use_keywords else 0.0
        q += 0.12 if spec.feedback else 0.0
        q += 0.08 if spec.revision else 0.0
        q += rng.uniform(-0.04, 0.04)
        q_final = _clamp(q)

        # Итерации: при ОС — траектория с улучшением Q_t; иначе один проход.
        n_iter = (spec.t_max if spec.feedback else 1)
        trajectory: list[dict[str, Any]] = []
        q_start = _clamp(q_final - (0.10 if spec.feedback else 0.0))
        reached = False
        stop_reason = "single_pass"
        for t in range(n_iter):
            frac = t / max(n_iter - 1, 1)
            q_t = _clamp(q_start + (q_final - q_start) * frac)
            # z-вектор, согласованный с q_t (выше q → ближе к эталону z≈0).
            dev = (1.0 - q_t)
            z_lex = round(-dev * 1.5 + rng.uniform(-0.2, 0.2), 3)
            z_sem = round(-dev * 1.8 + rng.uniform(-0.2, 0.2), 3)
            z_comp = round(dev * 0.5 + rng.uniform(-0.3, 0.3), 3)
            cls = self._classify(z_lex, z_sem, z_comp, q_t)
            trajectory.append({
                "iteration": t, "q_inf": round(q_t, 4),
                "z_lex": z_lex, "z_sem": z_sem, "z_comp": z_comp,
                "diagnostic_class": cls, "class_code": CLASS_CODES[cls],
            })
            if cls == 1:
                reached = True
                stop_reason = "reached_R_star"
                break
        if spec.feedback and not reached:
            stop_reason = "t_max_reached"

        final = trajectory[-1]
        comp_ratio = round(0.18 + rng.uniform(-0.03, 0.05), 3)
        kw_note = f" [КС:{spec.keyword_source}]" if spec.use_keywords else ""
        summary = f"[{spec.mode}/{spec.model}]{kw_note} реферат документа {doc.doc_id}."

        return RunResult(
            run_hash=spec.run_hash, mode=spec.mode, model=spec.model,
            keyword_source=spec.keyword_source, doc_id=doc.doc_id, summary=summary,
            lex_score=round(_clamp(0.4 - final["z_lex"] * 0.05), 4),
            sem_score=round(_clamp(0.7 - final["z_sem"] * 0.05), 4),
            comp_ratio=comp_ratio,
            z_lex=final["z_lex"], z_sem=final["z_sem"], z_comp=final["z_comp"],
            diagnostic_class=final["diagnostic_class"],
            class_code=final["class_code"], q_inf=final["q_inf"],
            n_iterations=len(trajectory), reached_target=reached,
            stop_reason=stop_reason, total_time_s=round(time.time() - t0, 4),
            trajectory=trajectory, executor=self.name, created_at=int(time.time()),
        )

    @staticmethod
    def _classify(z_lex: float, z_sem: float, z_comp: float, q: float) -> int:
        if q >= 0.8:
            return 1
        if z_comp > 1.5:
            return 5
        if z_comp < -1.5:
            return 6
        if z_sem < -1.2:
            return 3
        if z_lex < -1.2:
            return 4
        if z_lex > 1.2:
            return 2
        return 1 if q >= 0.7 else 3


class HttpExecutor:
    """Реальный исполнитель: вызывает сервисы KWE (/extract) и KGS (/iterate).

    Использует /iterate для ВСЕХ режимов: без ОС (E1/E2) — это t_max=1 (один
    проход + диагностика), с ОС (E3/E4/E5) — t_max из манифеста. Ключевые слова
    извлекаются через KWE, если режим их использует.

    Требует запущенных сервисов KWE_URL/KGS_URL и калибровочного профиля
    (calibration_name). Локально без сервисов вызовы упадут с сетевой ошибкой —
    это корректная обратная связь (прогон помечается error).
    """

    name = "http"

    def __init__(self, kwe_url: str, kgs_url: str, calibration_name: str | None,
                 top_k: int = 30, timeout: float = 600.0):
        self.kwe_url = (kwe_url or "").rstrip("/")
        self.kgs_url = (kgs_url or "").rstrip("/")
        self.calibration_name = calibration_name
        self.top_k = top_k
        self.timeout = timeout
        self._loaded_model: str | None = None  # кэш загруженной в KGS модели

    def _ensure_model(self, model: str) -> None:
        """Загружает модель в KGS при смене (KGS держит одну модель глобально).

        /iterate использует ТЕКУЩУЮ загруженную модель — без этого имя модели в
        манифесте не влияло бы на генерацию. Кэшируем, чтобы не перезагружать зря.
        """
        if not model or model in ("dummy/echo", self._loaded_model):
            return
        import httpx
        r = httpx.post(f"{self.kgs_url}/load_model",
                       json={"model_name": model}, timeout=self.timeout)
        r.raise_for_status()
        self._loaded_model = model

    def _extract_keywords(self, text: str) -> list[dict[str, Any]]:
        import httpx
        r = httpx.post(f"{self.kwe_url}/extract",
                       json={"text": text, "config_overrides": {"top_k": self.top_k}},
                       timeout=self.timeout)
        r.raise_for_status()
        kws = r.json().get("keywords", [])
        return [
            {"word": k.get("normalized_surface_form", ""), "weight": k.get("score", 0.0)}
            for k in kws if k.get("normalized_surface_form")
        ]

    def run(self, spec: RunSpec, doc: CorpusDoc) -> RunResult:
        import time

        import httpx
        t0 = time.time()
        if not self.calibration_name:
            raise ValueError(
                "HttpExecutor требует calibration_profile_id в манифесте (для /iterate)."
            )
        self._ensure_model(spec.model)
        keywords = self._extract_keywords(doc.text) if spec.use_keywords else []
        t_max = spec.t_max if spec.feedback else 1
        payload = {
            "text": doc.text, "keywords": keywords,
            "calibration_name": self.calibration_name,
            "t_max": t_max, "stagnation_window": 3, "stagnation_eps": 0.01,
        }
        r = httpx.post(f"{self.kgs_url}/iterate", json=payload, timeout=self.timeout)
        r.raise_for_status()
        resp = r.json()
        traj = resp.get("trajectory", []) or []
        final = traj[-1] if traj else {}
        fz = resp.get("final_z", {}) or {}
        return RunResult(
            run_hash=spec.run_hash, mode=spec.mode,
            model=resp.get("model", spec.model), keyword_source=spec.keyword_source,
            doc_id=doc.doc_id, summary=resp.get("best_summary", ""),
            lex_score=float(final.get("lex_score", 0.0)),
            sem_score=float(final.get("sem_score", 0.0)),
            comp_ratio=float(final.get("comp_ratio", 0.0)),
            z_lex=float(fz.get("lex", final.get("z_lex", 0.0))),
            z_sem=float(fz.get("sem", final.get("z_sem", 0.0))),
            z_comp=float(fz.get("comp", final.get("z_comp", 0.0))),
            diagnostic_class=int(resp.get("final_diagnostic_class",
                                          final.get("diagnostic_class", 1))),
            class_code=resp.get("final_class_code", final.get("class_code", "")),
            q_inf=float(resp.get("best_q_inf", final.get("q_inf", 0.0))),
            n_iterations=int(resp.get("total_iterations", len(traj))),
            reached_target=bool(resp.get("reached_target", False)),
            stop_reason=resp.get("stop_reason", ""),
            total_time_s=round(time.time() - t0, 4),
            trajectory=traj, executor=self.name, created_at=int(time.time()),
        )
