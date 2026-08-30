"""
Вклад стратегий генерации через поле `origin` (ответ на замечание M1).

Абляция «выключи компонент» меряет МАРЖИНАЛЬНЫЙ вклад и искажена эффектом
разбавления (n-граммы перекрывают дерево). Здесь считаем вклад, НЕ зависящий
от разбавления: для каждого совпавшего авторского КС смотрим, какие стратегии
породили совпавшего кандидата, и относим КС к «эксклюзивным» для стратегии,
если её кандидат — единственный источник совпадения (ни одна другая стратегия
не породила подходящего кандидата), либо к «совместным».

Два варианта:
- ГЕНЕРАТИВНЫЙ — по всему валидному пулу кандидатов (top_k не применяется):
  «незаменимость» стратегии, полностью независим от ранжирования/разбавления;
- ДОСТАВЛЕННЫЙ — только среди фактически выданных top-k: практический эффект
  (всё ещё проходит через ранжирование).

Один прогон извлечения на документ (полная конфигурация, top_k=None,
score_threshold=0, слияние off, нормализация вкл) даёт весь пул с origin;
доставленный набор реконструируется отсечкой по порогу и top-k из того же пула.
Метрики считаются сразу по нескольким режимам совпадения (exact/lemma/partial)
— извлечение общее, матчинг дешёвый.
"""
import threading
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional

from .ablation import default_db_factory, read_corpus
from .evaluation.matching import Matcher, MatchMode
from .utils.logging import get_logger

logger = get_logger(__name__)

# Стратегии генерации, по которым раскладываем вклад (chunk по умолчанию off)
STRATEGIES = ["dep", "ngram", "single", "chunk"]
DEFAULT_MODES = ["exact", "lemma", "partial"]

# Пул: полная конфигурация без отсечек и слияния — весь валидный пул с origin
_POOL_OVERRIDES = {
    "top_k": None, "score_threshold": 0.0, "use_semantic_merging": False,
    "use_dep_candidates": True, "use_single_candidates": True,
    "use_ngram_candidates": True, "normalize_phrases": True,
}
DELIVERED_THRESHOLD = 0.1  # канонический порог выдачи


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class _Acc:
    """Аккумулятор классификаций для одного (режим, вариант)."""
    def __init__(self):
        self.total_gold = 0
        self.matched = 0
        self.exclusive = Counter()  # label -> кол-во КС, эксклюзивных стратегии
        self.shared = 0             # совпадение обеспечено ≥2 стратегиями

    def add_doc(self, gold: List[str], pool, matcher: Matcher):
        self.total_gold += len(gold)
        for g in gold:
            union = set()
            for item in pool:
                if matcher.match(item.normalized_surface_form, g):
                    union |= set(item.origin or [])
            if not union:
                continue
            self.matched += 1
            known = union & set(STRATEGIES)
            key = known if known else union
            if len(key) == 1:
                self.exclusive[next(iter(key))] += 1
            else:
                self.shared += 1

    def to_dict(self) -> Dict:
        m = self.matched or 1
        labels = [s for s in STRATEGIES if self.exclusive.get(s)]
        return {
            "total_gold": self.total_gold,
            "matched": self.matched,
            "matched_share_of_gold": round(self.matched / (self.total_gold or 1), 4),
            "exclusive": {s: self.exclusive.get(s, 0) for s in labels},
            "exclusive_share_of_matched": {
                s: round(self.exclusive.get(s, 0) / m, 4) for s in labels},
            "exclusive_share_of_gold": {
                s: round(self.exclusive.get(s, 0) / (self.total_gold or 1), 4)
                for s in labels},
            "shared": self.shared,
            "shared_share_of_matched": round(self.shared / m, 4),
        }


@dataclass
class OriginTask:
    task_id: str
    source: Optional[str]
    tag: Optional[str]
    limit: Optional[int]
    top_k: int
    match_modes: List[str]
    export: List[str]
    status: str = "pending"
    total: int = 0
    processed: int = 0
    num_documents: int = 0
    current: Optional[Dict] = None
    error: Optional[str] = None
    results: List[Dict] = field(default_factory=list)  # по режимам
    export_files: List[str] = field(default_factory=list)
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    cancel_requested: bool = False

    def to_status(self) -> Dict:
        return {
            "task_id": self.task_id, "status": self.status,
            "source": self.source, "tag": self.tag, "limit": self.limit,
            "top_k": self.top_k, "match_modes": self.match_modes,
            "total": self.total, "processed": self.processed,
            "num_documents": self.num_documents, "current": self.current,
            "error": self.error, "results": self.results,
            "export_files": self.export_files,
            "started_at": self.started_at, "finished_at": self.finished_at,
        }


class OriginRunner:
    """Фоновые задачи анализа вклада стратегий по origin."""

    def __init__(self, service_provider: Callable,
                 db_factory: Callable[[Optional[str]], object] = default_db_factory):
        self.service_provider = service_provider
        self.db_factory = db_factory
        self._tasks: Dict[str, OriginTask] = {}
        self._lock = threading.Lock()

    def start(self, source, tag, limit, top_k, match_modes, export, dsn) -> OriginTask:
        task = OriginTask(
            task_id=str(uuid.uuid4()), source=source, tag=tag, limit=limit,
            top_k=top_k, match_modes=[MatchMode(m).value for m in match_modes],
            export=list(export or []))
        with self._lock:
            self._tasks[task.task_id] = task
        thread = threading.Thread(target=self._run, args=(task, dsn),
                                  name=f"kwe-origin-{task.task_id[:8]}", daemon=True)
        task._thread = thread
        thread.start()
        return task

    def get(self, task_id):
        with self._lock:
            return self._tasks.get(task_id)

    def list(self):
        with self._lock:
            return list(self._tasks.values())

    def cancel(self, task_id):
        task = self.get(task_id)
        if task is not None:
            task.cancel_requested = True
        return task

    # ------------------------------------------------------------------
    def _run(self, task: OriginTask, dsn: Optional[str]) -> None:
        db = None
        try:
            task.status = "running"
            task.started_at = _now()
            service = self.service_provider()

            db = self.db_factory(dsn)
            texts, gold = read_corpus(db, task.source, task.tag, task.limit)
            db.close()
            db = None

            task.num_documents = len(gold)
            task.total = len(gold)
            matchers = {m: Matcher(MatchMode(m)) for m in task.match_modes}
            # аккумуляторы: [mode][variant]
            accs = {m: {"generative": _Acc(), "delivered": _Acc()}
                    for m in task.match_modes}
            logger.info(f"[origin {task.task_id[:8]}] {len(gold)} докум., "
                        f"режимы {task.match_modes}")

            from .kwe_types import Document
            for doc_id, text in texts.items():
                if task.cancel_requested:
                    task.status = "cancelled"
                    return
                task.current = {"publication_id": doc_id}
                try:
                    out = service.extract(Document(doc_id=str(doc_id), text=text),
                                          dict(_POOL_OVERRIDES))
                    pool = out.keywords
                except Exception:
                    logger.exception(f"[origin] extract failed (id={doc_id})")
                    task.processed += 1
                    continue

                delivered = [i for i in pool
                             if i.score >= DELIVERED_THRESHOLD][:task.top_k]
                g = gold[doc_id]
                for m in task.match_modes:
                    accs[m]["generative"].add_doc(g, pool, matchers[m])
                    accs[m]["delivered"].add_doc(g, delivered, matchers[m])
                task.processed += 1

            task.results = [{
                "match_mode": m,
                "generative": accs[m]["generative"].to_dict(),
                "delivered": accs[m]["delivered"].to_dict(),
            } for m in task.match_modes]
            task.export_files = self._export(task)
            task.status = "done"
            logger.info(f"[origin {task.task_id[:8]}] готово")
        except Exception as e:
            task.status = "failed"
            task.error = str(e)
            logger.exception(f"[origin {task.task_id[:8]}] задача упала")
        finally:
            task.current = None
            task.finished_at = _now()
            if db is not None:
                try:
                    db.close()
                except Exception:
                    pass

    # ------------------------------------------------------------------
    def _export(self, task: OriginTask) -> List[str]:
        if not task.export:
            return []
        import json
        from .evaluation.runner import MODULE_ROOT
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_dir = Path(MODULE_ROOT) / "results" / "origin" / stamp
        out_dir.mkdir(parents=True, exist_ok=True)
        summary = {
            "created": _now(), "kind": "origin_contribution",
            "source": task.source, "tag": task.tag, "limit": task.limit,
            "top_k": task.top_k, "num_documents": task.num_documents,
            "results": task.results,
        }
        paths = [str(out_dir / "summary.json")]
        (out_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        for fmt in task.export:
            if fmt == "csv":
                p = out_dir / "summary.csv"
                p.write_text(render_csv(task.results), encoding="utf-8")
                paths.append(str(p))
            elif fmt == "markdown":
                p = out_dir / "summary.md"
                p.write_text(render_markdown(task.results), encoding="utf-8")
                paths.append(str(p))
        return paths


# ---------------------------------------------------------------------------
# Экспорт таблицы вклада
# ---------------------------------------------------------------------------
_LABEL_RU = {"dep": "дерево", "ngram": "n-граммы", "single": "одиночные",
             "chunk": "чанки"}


def _rows(results: List[Dict]):
    header = ["режим", "вариант", "matched", "matched/gold"] + \
        [f"{_LABEL_RU.get(s, s)} (экскл.)" for s in STRATEGIES] + ["совместные"]
    rows = []
    for r in results:
        for variant in ("generative", "delivered"):
            d = r[variant]
            row = [r["match_mode"], variant, str(d["matched"]),
                   f'{d["matched_share_of_gold"]:.4f}']
            for s in STRATEGIES:
                row.append(f'{d["exclusive_share_of_matched"].get(s, 0.0):.4f}')
            row.append(f'{d["shared_share_of_matched"]:.4f}')
            rows.append(row)
    return header, rows


def render_csv(results: List[Dict]) -> str:
    header, rows = _rows(results)
    return "\n".join([",".join(header)] + [",".join(r) for r in rows]) + "\n"


def render_markdown(results: List[Dict]) -> str:
    header, rows = _rows(results)
    lines = ["# Вклад стратегий генерации по origin (доля эксклюзивных совпадений)",
             "", "| " + " | ".join(header) + " |",
             "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines) + "\n"
