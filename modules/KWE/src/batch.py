"""
Пакетная обработка корпуса из БД (бриф §5).

Прогон выбранных методов извлечения над выборкой `publications`
(фильтры source/tag, целевой корпус — source='480') с записью терминов
в `publication_keywords` (source='extracted', вес = оценка метода)
с привязкой к методу (`extraction_methods.name` = имя метода реестра).

Простая реализация без брокеров: поток `threading.Thread`, статусы задач —
в памяти процесса (при рестарте сервиса история задач теряется).
"""
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional

from .extractors.base import BaseExtractor
from .utils.logging import get_logger

logger = get_logger(__name__)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def default_db_factory(dsn: Optional[str]):
    """Подключение к общей БД через data/db.py (см. src/db.py)."""
    from .db import Database
    return Database(dsn) if dsn else Database()


def _publication_text(pub: dict) -> Optional[str]:
    """clean_text (приоритет) или full_text; None, если оба пусты."""
    text = (pub.get("clean_text") or "").strip()
    if text:
        return text
    text = (pub.get("full_text") or "").strip()
    return text or None


@dataclass
class BatchTask:
    """Состояние одной задачи пакетной обработки."""
    task_id: str
    methods: List[str]
    source: Optional[str]
    tag: Optional[str]
    top_k: Optional[int]
    params: Optional[Dict]
    overwrite: bool
    limit: Optional[int]
    status: str = "pending"        # pending | running | done | failed | cancelled
    total: int = 0                 # публикаций × методов (план)
    processed: int = 0
    skipped: int = 0
    failed: int = 0
    methods_done: List[str] = field(default_factory=list)
    current: Optional[Dict] = None  # {"method": ..., "publication_id": ...}
    error: Optional[str] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    cancel_requested: bool = False

    def to_status(self) -> Dict:
        return {
            "task_id": self.task_id,
            "status": self.status,
            "methods": self.methods,
            "source": self.source,
            "tag": self.tag,
            "top_k": self.top_k,
            "overwrite": self.overwrite,
            "limit": self.limit,
            "total": self.total,
            "processed": self.processed,
            "skipped": self.skipped,
            "failed": self.failed,
            "methods_done": self.methods_done,
            "current": self.current,
            "error": self.error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


class BatchRunner:
    """Запуск и учёт фоновых задач пакетной обработки."""

    def __init__(self, registry: Dict[str, BaseExtractor],
                 db_factory: Callable[[Optional[str]], object] = default_db_factory):
        self.registry = registry
        self.db_factory = db_factory
        self._tasks: Dict[str, BatchTask] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Публичный интерфейс
    # ------------------------------------------------------------------
    def start(self, methods: List[str], source: Optional[str], tag: Optional[str],
              top_k: Optional[int], params: Optional[Dict], overwrite: bool,
              limit: Optional[int], dsn: Optional[str]) -> BatchTask:
        """Создать задачу и запустить фоновый поток (методы уже провалидированы)."""
        task = BatchTask(
            task_id=str(uuid.uuid4()),
            methods=list(methods), source=source, tag=tag,
            top_k=top_k, params=params, overwrite=overwrite, limit=limit,
        )
        with self._lock:
            self._tasks[task.task_id] = task

        thread = threading.Thread(
            target=self._run, args=(task, dsn),
            name=f"kwe-batch-{task.task_id[:8]}", daemon=True,
        )
        task._thread = thread  # для join в тестах
        thread.start()
        return task

    def get(self, task_id: str) -> Optional[BatchTask]:
        with self._lock:
            return self._tasks.get(task_id)

    def list(self) -> List[BatchTask]:
        with self._lock:
            return list(self._tasks.values())

    def cancel(self, task_id: str) -> Optional[BatchTask]:
        """Запросить отмену; поток остановится между публикациями."""
        task = self.get(task_id)
        if task is not None:
            task.cancel_requested = True
        return task

    # ------------------------------------------------------------------
    # Фоновый прогон
    # ------------------------------------------------------------------
    def _run(self, task: BatchTask, dsn: Optional[str]) -> None:
        db = None
        try:
            db = self.db_factory(dsn)
            task.status = "running"
            task.started_at = _now()

            per_method = db.count_publications_filtered(source=task.source, tag=task.tag)
            if task.limit:
                per_method = min(per_method, task.limit)
            task.total = per_method * len(task.methods)
            logger.info(f"[batch {task.task_id[:8]}] {per_method} публикаций × "
                        f"{len(task.methods)} методов")

            for method in task.methods:
                extractor = self.registry[method]
                extractor.ensure_available()
                method_id = db.add_extraction_method(method, extractor.title or None)

                seen = 0
                for pub in db.iter_publications_filtered(source=task.source, tag=task.tag):
                    if task.cancel_requested:
                        task.status = "cancelled"
                        logger.info(f"[batch {task.task_id[:8]}] отменена")
                        return
                    if task.limit and seen >= task.limit:
                        break
                    seen += 1

                    pub_id = pub["id"]
                    task.current = {"method": method, "publication_id": pub_id}

                    existing = db.get_keywords(pub_id, source="extracted")
                    has_for_method = any(kw.get("method") == method for kw in existing)
                    if has_for_method and not task.overwrite:
                        task.skipped += 1
                        continue

                    text = _publication_text(pub)
                    if not text:
                        logger.warning(f"[batch] пустой текст id={pub_id}, пропуск")
                        task.skipped += 1
                        continue

                    try:
                        terms = extractor.extract(text, top_k=task.top_k,
                                                  params=task.params or None)
                    except Exception:
                        logger.exception(f"[batch] ошибка извлечения "
                                         f"(id={pub_id}, method={method})")
                        task.failed += 1
                        continue

                    if has_for_method and task.overwrite:
                        db.delete_extracted_keywords(pub_id, method_id)
                    # В БД пишем нормализованную форму (для dep_tree —
                    # согласованный им. падеж): лучше совпадает с авторскими
                    # КС при оценке. term (как в тексте) — в meta извлечения.
                    pairs = [(t.normalized or t.term, t.score) for t in terms]
                    if pairs:
                        db.add_extracted_keywords(pub_id, method_id, pairs)
                    task.processed += 1

                task.methods_done.append(method)

            task.status = "done"
            logger.info(f"[batch {task.task_id[:8]}] готово: "
                        f"{task.processed} обработано, {task.skipped} пропущено, "
                        f"{task.failed} ошибок")
        except Exception as e:
            task.status = "failed"
            task.error = str(e)
            logger.exception(f"[batch {task.task_id[:8]}] задача упала")
        finally:
            task.current = None
            task.finished_at = _now()
            if db is not None:
                try:
                    db.close()
                except Exception:
                    pass
