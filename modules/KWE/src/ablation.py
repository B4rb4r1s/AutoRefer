"""
Абляционное исследование основного метода (§4): поочерёдно отключаем
компоненты алгоритма и измеряем вклад каждого по метрикам против авторских
ключевых слов.

Конфигурация = набор оверрайдов ExtractionConfig (стратегии генерации
кандидатов + нормализация формы). Для каждой конфигурации прогоняем
извлечение по подвыборке корпуса и считаем F1@k / MAP / Coverage
(переиспользуется src/evaluation).

Тяжёлый прогон (докум. × конфигураций) — в фоне (threading, без брокеров),
со статусом/прогрессом; результат — таблица «конфигурация × метрика».
Семантическое слияние (fastText) в абляции отключено — оно не входит в
изучаемые компоненты и замедляет прогон.
"""
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional

from .evaluation.matching import Matcher, MatchMode
from .evaluation.metrics import evaluate_method
from .utils.logging import get_logger

logger = get_logger(__name__)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# Общие оверрайды для всех абляционных прогонов: слияние выключено
# (не изучаемый компонент, ускоряет), парсер включён (нужен деревам и норме).
_BASE_OVERRIDES = {"use_semantic_merging": False, "use_dependency_parsing": True}


@dataclass
class Configuration:
    """Одна конфигурация абляции: имя + оверрайды ExtractionConfig."""
    name: str
    overrides: Dict = field(default_factory=dict)
    isolates: str = ""  # что изолирует (для таблицы/подсказки)

    def effective(self, top_k: Optional[int]) -> Dict:
        ov = dict(_BASE_OVERRIDES)
        ov.update(self.overrides)
        if top_k is not None:
            ov["top_k"] = top_k
        return ov


# Канонические 4 строки из таблицы исследования
CANONICAL_PRESETS: List[Configuration] = [
    Configuration("Полная", {}, "базовая линия"),
    Configuration("Без обхода дерева", {"use_dep_candidates": False},
                  "вклад обхода дерева"),
    Configuration("Без нормализации", {"normalize_phrases": False},
                  "вклад нормализации формы"),
    Configuration("Только дерево",
                  {"use_single_candidates": False, "use_ngram_candidates": False},
                  "вклад страховочных стратегий"),
]


def default_db_factory(dsn: Optional[str]):
    from .db import Database
    return Database(dsn) if dsn else Database()


def _publication_text(pub: dict) -> Optional[str]:
    text = (pub.get("clean_text") or "").strip()
    if text:
        return text
    text = (pub.get("full_text") or "").strip()
    return text or None


def read_corpus(db, source, tag, limit):
    """Собрать {doc_id: text} и gold {doc_id: авторские КС} из БД.

    Общий ридер для абляции и анализа вклада стратегий (origin).
    """
    texts, gold = {}, {}
    seen = 0
    for pub in db.iter_publications_filtered(source=source, tag=tag):
        if limit and seen >= limit:
            break
        seen += 1
        pub_id = pub["id"]
        author = [kw["word"] for kw in db.get_keywords(pub_id, source="author")]
        text = _publication_text(pub)
        if not author or not text:
            continue
        gold[pub_id] = author
        texts[pub_id] = text
    return texts, gold


@dataclass
class AblationTask:
    """Состояние одной задачи абляционного исследования."""
    task_id: str
    configs: List[Configuration]
    source: Optional[str]
    tag: Optional[str]
    limit: Optional[int]
    top_k: Optional[int]
    match_mode: str
    k_values: List[int]
    export: List[str]
    status: str = "pending"      # pending|running|done|failed|cancelled
    total: int = 0               # конфигураций × документов
    processed: int = 0
    num_documents: int = 0
    current: Optional[Dict] = None
    error: Optional[str] = None
    results: List[Dict] = field(default_factory=list)  # по конфигурациям
    export_files: List[str] = field(default_factory=list)
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    cancel_requested: bool = False

    def to_status(self) -> Dict:
        return {
            "task_id": self.task_id,
            "status": self.status,
            "configs": [c.name for c in self.configs],
            "source": self.source, "tag": self.tag, "limit": self.limit,
            "match_mode": self.match_mode, "k_values": self.k_values,
            "total": self.total, "processed": self.processed,
            "num_documents": self.num_documents,
            "current": self.current, "error": self.error,
            "results": self.results, "export_files": self.export_files,
            "started_at": self.started_at, "finished_at": self.finished_at,
        }


class AblationRunner:
    """Запуск и учёт фоновых задач абляции."""

    def __init__(self, service_provider: Callable,
                 db_factory: Callable[[Optional[str]], object] = default_db_factory):
        self.service_provider = service_provider
        self.db_factory = db_factory
        self._tasks: Dict[str, AblationTask] = {}
        self._lock = threading.Lock()

    def start(self, configs: List[Configuration], source, tag, limit, top_k,
              match_mode, k_values, export, dsn) -> AblationTask:
        task = AblationTask(
            task_id=str(uuid.uuid4()), configs=list(configs), source=source,
            tag=tag, limit=limit, top_k=top_k, match_mode=MatchMode(match_mode).value,
            k_values=sorted(k_values), export=list(export or []))
        with self._lock:
            self._tasks[task.task_id] = task
        thread = threading.Thread(target=self._run, args=(task, dsn),
                                  name=f"kwe-ablation-{task.task_id[:8]}", daemon=True)
        task._thread = thread
        thread.start()
        return task

    def get(self, task_id: str) -> Optional[AblationTask]:
        with self._lock:
            return self._tasks.get(task_id)

    def list(self) -> List[AblationTask]:
        with self._lock:
            return list(self._tasks.values())

    def cancel(self, task_id: str) -> Optional[AblationTask]:
        task = self.get(task_id)
        if task is not None:
            task.cancel_requested = True
        return task

    # ------------------------------------------------------------------
    def _read_corpus(self, db, source, tag, limit):
        return read_corpus(db, source, tag, limit)

    def _run(self, task: AblationTask, dsn: Optional[str]) -> None:
        db = None
        try:
            task.status = "running"
            task.started_at = _now()
            service = self.service_provider()

            db = self.db_factory(dsn)
            texts, gold = self._read_corpus(db, task.source, task.tag, task.limit)
            db.close()
            db = None

            task.num_documents = len(gold)
            task.total = len(task.configs) * len(gold)
            matcher = Matcher(MatchMode(task.match_mode))
            logger.info(f"[abl {task.task_id[:8]}] {len(gold)} докум. × "
                        f"{len(task.configs)} конфигураций")

            if not gold:
                task.status = "done"
                return

            results = []
            from .kwe_types import Document
            for cfg in task.configs:
                overrides = cfg.effective(task.top_k)
                predictions: Dict[int, List[str]] = {}
                for doc_id, text in texts.items():
                    if task.cancel_requested:
                        task.status = "cancelled"
                        return
                    task.current = {"config": cfg.name, "publication_id": doc_id}
                    try:
                        out = service.extract(Document(doc_id=str(doc_id), text=text),
                                              dict(overrides))
                        predictions[doc_id] = [kw.normalized_surface_form
                                               for kw in out.keywords]
                    except Exception:
                        logger.exception(f"[abl] extract failed "
                                         f"(cfg={cfg.name}, id={doc_id})")
                        predictions[doc_id] = []
                    task.processed += 1

                ev = evaluate_method(cfg.name, predictions, gold, matcher, task.k_values)
                row = ev.to_dict()
                row["isolates"] = cfg.isolates
                results.append(row)

            task.results = results
            task.export_files = self._export(task, results)
            task.status = "done"
            logger.info(f"[abl {task.task_id[:8]}] готово")
        except Exception as e:
            task.status = "failed"
            task.error = str(e)
            logger.exception(f"[abl {task.task_id[:8]}] задача упала")
        finally:
            task.current = None
            task.finished_at = _now()
            if db is not None:
                try:
                    db.close()
                except Exception:
                    pass

    def _export(self, task: AblationTask, results: List[Dict]) -> List[str]:
        if not task.export:
            return []
        from pathlib import Path
        from .evaluation.runner import export_summary, MODULE_ROOT
        summary = {
            "created": _now(), "source": task.source, "tag": task.tag,
            "limit": task.limit, "match_mode": task.match_mode,
            "k_values": task.k_values, "num_documents": task.num_documents,
            "kind": "ablation", "results": results,
        }
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_dir = Path(MODULE_ROOT) / "results" / "ablation" / stamp
        return export_summary(summary, task.export, out_dir=out_dir)
