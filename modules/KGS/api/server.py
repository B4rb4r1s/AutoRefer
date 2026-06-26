"""KGS REST API — обёртка над KGS/src/summarizer.py + iterative_summarizer.py.

Эндпоинты:
    GET  /health
    GET  /models
    POST /load_model         {"model_name": "..."}
    POST /summarize          {"text": "...", "keywords": [...], ...}

    GET  /calibrations                       — список JSON-файлов калибровки
    GET  /calibrations/{name}                — содержимое одного файла
    POST /calibrations/start                 — запуск scripts/calibrate.py в фоне
    GET  /calibrations/jobs/{job_id}         — статус/хвост лога

    POST /iterate                            — итеративная генерация (Алгоритм 2.1)

    GET  /prompts                            — диагностические системные промпты
    PUT  /prompts                            — переопределить промпты (yaml-override)

Тяжёлая модель загружается синхронно в lifespan. При /load_model
текущая модель освобождается и грузится новая (синхронно — занимает
обычно секунды-минуты на сервере с GPU).
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# ── Подключаем корень KGS, чтобы работали `from src...` импорты ──
KGS_ROOT = Path(__file__).resolve().parent.parent
if str(KGS_ROOT) not in sys.path:
    sys.path.insert(0, str(KGS_ROOT))

from src.config import Config, load_config  # noqa: E402
from src.model_loader import load_model, load_tokenizer  # noqa: E402
from src.summarizer import generate_summary, generate_summary_from_theta  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s | %(message)s",
)
logger = logging.getLogger("kgs.api")


CALIBRATION_DIR = KGS_ROOT / "calibration"
PROMPT_OVERRIDE_FILE = Path(
    os.getenv("KGS_PROMPT_OVERRIDES", str(KGS_ROOT / "api" / "prompts_override.yaml"))
)
JOBS_DIR = Path(os.getenv("KGS_JOBS_DIR", "/tmp/kgs-jobs"))
JOBS_DIR.mkdir(parents=True, exist_ok=True)


# ── Глобальное состояние сервиса ──────────────────────────────────────
class State:
    cfg: Optional[Config] = None
    model: Any = None
    tokenizer: Any = None


STATE = State()

DEFAULT_AVAILABLE_MODELS = [
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen3-8B",
    "ai-sage/GigaChat3-10B-A1.8B-bf16",
    "yandex/YandexGPT-5-Lite-8B-instruct",
    "IlyaGusev/saiga_llama_12b",
    "IlyaGusev/saiga_nemo_12b",
    "google/gemma-3-4b-it",
]


def _available_models() -> list[str]:
    env = os.getenv("KGS_AVAILABLE_MODELS")
    if env:
        return [m.strip() for m in env.split(",") if m.strip()]
    return list(DEFAULT_AVAILABLE_MODELS)


def _cached_models() -> list[str]:
    """Модели, уже скачанные в HF-кэш (загружаются быстро, без докачки).

    Сканирует каталоги вида `models--{org}--{name}`. Источники: cfg.model.cache_dir
    (относительно KGS_ROOT), HF_HOME/hub, ~/.cache/huggingface/hub.
    """
    dirs: list[Path] = []
    if STATE.cfg is not None:
        cd = getattr(STATE.cfg.model, "cache_dir", None)
        if cd:
            p = Path(cd)
            dirs.append(p if p.is_absolute() else KGS_ROOT / cd)
    hf_home = os.getenv("HF_HOME")
    if hf_home:
        dirs.append(Path(hf_home) / "hub")
    dirs.append(Path.home() / ".cache" / "huggingface" / "hub")

    out: set[str] = set()
    for d in dirs:
        try:
            if d and d.exists():
                for child in d.glob("models--*"):
                    out.add("/".join(child.name[len("models--"):].split("--")))
        except Exception:  # noqa: BLE001 — скан кэша не должен ронять эндпоинт
            continue
    return sorted(out)


def _config_path() -> Path:
    p = os.getenv("KGS_CONFIG", str(KGS_ROOT / "config.yaml"))
    return Path(p)


def _load_into_state(cfg: Config) -> None:
    """Перезагружает модель и токенизатор в глобальный STATE."""
    if STATE.model is not None:
        logger.info("Освобождение предыдущей модели...")
        try:
            import torch

            del STATE.model
            STATE.model = None
            STATE.tokenizer = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            logger.warning("Не удалось освободить модель: %s", e)

    STATE.cfg = cfg
    STATE.tokenizer = load_tokenizer(cfg)
    STATE.model = load_model(cfg)


def _read_overrides_file() -> dict[str, Any]:
    """Читает override-файл и нормализует к структуре
    {"instructions": {...}, "target_words": {...}}.

    Принимает два формата:
      - новый: {"instructions": {INSTR_*: str}, "target_words": {INSTR_*: int}}
      - старый плоский: {INSTR_*: str}  (только тексты инструкций)
    """
    if not PROMPT_OVERRIDE_FILE.exists():
        return {"instructions": {}, "target_words": {}}
    try:
        with open(PROMPT_OVERRIDE_FILE, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        if not isinstance(raw, dict):
            return {"instructions": {}, "target_words": {}}

        if "instructions" in raw or "target_words" in raw:
            instructions = raw.get("instructions") or {}
            target_words = raw.get("target_words") or {}
        else:
            # legacy плоский формат
            instructions = {k: v for k, v in raw.items() if isinstance(v, str)}
            target_words = {}
        return {
            "instructions": instructions if isinstance(instructions, dict) else {},
            "target_words": target_words if isinstance(target_words, dict) else {},
        }
    except Exception as e:  # noqa: BLE001
        logger.warning("Ошибка чтения override промптов: %s", e)
        return {"instructions": {}, "target_words": {}}


def _apply_prompt_overrides() -> dict[str, Any]:
    """Применить override-файл к prompt_library.INSTRUCTIONS и
    prompt_library.INSTRUCTION_DEFAULT_LENGTH, если он существует.

    Возвращает {"instructions": [...], "target_words": [...]} —
    списки применённых ключей.
    """
    data = _read_overrides_file()
    instructions = data["instructions"]
    target_words = data["target_words"]

    from src import prompt_library

    applied_instr: list[str] = []
    for key, value in instructions.items():
        if key in prompt_library.INSTRUCTIONS and isinstance(value, str):
            prompt_library.INSTRUCTIONS[key] = value
            applied_instr.append(key)

    applied_tw: list[str] = []
    for key, value in target_words.items():
        if key in prompt_library.INSTRUCTION_DEFAULT_LENGTH:
            try:
                prompt_library.INSTRUCTION_DEFAULT_LENGTH[key] = int(value)
                applied_tw.append(key)
            except (TypeError, ValueError):
                pass

    if applied_instr or applied_tw:
        logger.info(
            "Применены overrides — instructions: %s, target_words: %s",
            applied_instr, applied_tw,
        )
    return {"instructions": applied_instr, "target_words": applied_tw}


# ── Lifespan ───────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(_: FastAPI):
    cfg_path = _config_path()
    logger.info("Загрузка конфигурации из %s", cfg_path)
    cfg = load_config(cfg_path)

    env_model = os.getenv("KGS_MODEL_NAME")
    if env_model:
        logger.info("Override model.name через KGS_MODEL_NAME=%s", env_model)
        cfg.model.name = env_model

    _apply_prompt_overrides()

    if os.getenv("KGS_LAZY_LOAD", "false").lower() in ("1", "true", "yes"):
        logger.info("KGS_LAZY_LOAD=true → модель будет загружена при первом запросе")
        STATE.cfg = cfg
    else:
        _load_into_state(cfg)

    yield


app = FastAPI(title="KGS API", version="0.2.0", lifespan=lifespan)


# ─────────────────────────────────────────────────────────────────────
# Pydantic-схемы
# ─────────────────────────────────────────────────────────────────────
class KeywordItem(BaseModel):
    word: str
    weight: float | None = None


class SummarizeRequest(BaseModel):
    text: str
    keywords: list[KeywordItem] = []
    use_keywords: bool = True
    generation_overrides: dict[str, Any] = {}
    # Override-ы для cfg.model (например, max_seq_len для ускорения генерации
    # на коротких документах при больших настройках в config.yaml)
    model_overrides: dict[str, Any] = {}
    system_prompt_base: str | None = None
    system_prompt_keywords_addendum: str | None = None


class LoadModelRequest(BaseModel):
    model_name: str


class IterateRequest(BaseModel):
    text: str
    keywords: list[KeywordItem] = []
    calibration_name: str  # имя файла в KGS/calibration (без пути)
    t_max: int = 5
    stagnation_window: int = 3
    stagnation_eps: float = 0.01
    theta_0: dict[str, Any] | None = None  # начальные {instruction, format, k, temperature, target_words}


class CalibrateStartRequest(BaseModel):
    output_name: str = "calib_portal.json"
    source: str | None = None
    tag: str | None = None
    n: int | None = None
    kfold: int | None = None
    bootstrap: int | None = None
    from_db: bool = True
    lex_mode: str = "rougeL"
    rouge_measure: str = "p"
    compression_unit: str = "chars"
    lemmatize: bool = True
    classification_mode: str = "tau_zscore"
    classification_alpha: float = 10.0
    outlier_tau: float = 3.0
    extra_set: list[str] = []  # дополнительные --set ключ=значение


class PromptsRequest(BaseModel):
    """PUT /prompts payload.

    instructions — переопределение текстов системных промптов
    target_words — переопределение дефолтной длины реферата (в словах)
                   для каждой инструкции
    """
    instructions: dict[str, str] = {}
    target_words: dict[str, int] = {}


# ─────────────────────────────────────────────────────────────────────
# Базовые эндпоинты (Этап 1)
# ─────────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {
        "status": "healthy" if STATE.model is not None else "loading",
        "model": STATE.cfg.model.name if STATE.cfg else None,
        "model_loaded": STATE.model is not None,
    }


@app.get("/models")
async def models():
    return {
        "current": STATE.cfg.model.name if STATE.cfg else None,
        "available": _available_models(),
        "cached": _cached_models(),
        "loaded": STATE.model is not None,
    }


@app.post("/load_model")
async def load_model_ep(req: LoadModelRequest):
    if STATE.cfg is None:
        raise HTTPException(503, "Конфиг не загружен")
    if req.model_name == STATE.cfg.model.name and STATE.model is not None:
        return {"status": "ok", "model": req.model_name, "reloaded": False}

    new_cfg = load_config(_config_path())
    new_cfg.model.name = req.model_name
    try:
        _load_into_state(new_cfg)
    except Exception as e:  # noqa: BLE001
        logger.exception("Ошибка загрузки модели %s", req.model_name)
        raise HTTPException(500, f"Не удалось загрузить модель: {e}")
    return {"status": "ok", "model": req.model_name, "reloaded": True}


def _ensure_model_loaded():
    if STATE.cfg is None:
        raise HTTPException(503, "Конфиг не загружен")
    if STATE.model is None or STATE.tokenizer is None:
        try:
            _load_into_state(STATE.cfg)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(503, f"Модель не загружена: {e}")


@app.post("/summarize")
async def summarize(req: SummarizeRequest):
    _ensure_model_loaded()

    cfg = STATE.cfg
    gen = cfg.generation
    backup = {k: getattr(gen, k) for k in vars(gen).keys()}
    for k, v in req.generation_overrides.items():
        if hasattr(gen, k):
            setattr(gen, k, v)

    # Model overrides (max_seq_len и т.п. — без перезагрузки веса модели)
    model_backup = {k: getattr(cfg.model, k) for k in vars(cfg.model).keys()}
    for k, v in (req.model_overrides or {}).items():
        if hasattr(cfg.model, k):
            setattr(cfg.model, k, v)

    prompt_backup = (
        cfg.prompt.system_prompt_base,
        cfg.prompt.system_prompt_keywords_addendum,
    )
    if req.system_prompt_base is not None:
        cfg.prompt.system_prompt_base = req.system_prompt_base
    if req.system_prompt_keywords_addendum is not None:
        cfg.prompt.system_prompt_keywords_addendum = req.system_prompt_keywords_addendum

    keywords_payload = [
        {"word": k.word, "weight": k.weight} for k in req.keywords
    ]

    t0 = time.time()
    try:
        result = generate_summary(
            STATE.model, STATE.tokenizer,
            text=req.text, keywords=keywords_payload, cfg=cfg,
            use_keywords=req.use_keywords,
        )
    except Exception as e:  # noqa: BLE001
        logger.exception("Ошибка генерации")
        raise HTTPException(500, f"Generation failed: {e}")
    finally:
        for k, v in backup.items():
            setattr(gen, k, v)
        for k, v in model_backup.items():
            setattr(cfg.model, k, v)
        cfg.prompt.system_prompt_base = prompt_backup[0]
        cfg.prompt.system_prompt_keywords_addendum = prompt_backup[1]

    elapsed_ms = int((time.time() - t0) * 1000)

    return {
        "summary": result.text,
        "keywords_used": result.keywords_used,
        "prompt_tokens": result.prompt_tokens,
        "generated_length": result.generated_length,
        "model": cfg.model.name,
        "time_ms": elapsed_ms,
    }


# ─────────────────────────────────────────────────────────────────────
# Калибровка (Этап 2)
# ─────────────────────────────────────────────────────────────────────
def _list_calibration_files() -> list[dict[str, Any]]:
    if not CALIBRATION_DIR.exists():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(CALIBRATION_DIR.glob("*.json")):
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:  # noqa: BLE001
            out.append({"name": p.name, "error": str(e)})
            continue
        # Файлы _ci.json — это доверительные интервалы, не сама калибровка
        is_ci = p.stem.endswith("_ci")
        out.append({
            "name": p.name,
            "kind": "ci" if is_ci else "calibration",
            "size_bytes": p.stat().st_size,
            "modified": int(p.stat().st_mtime),
            "summary": _calibration_summary(data) if not is_ci else None,
        })
    return out


def _calibration_summary(data: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "corpus_size", "calibration_method",
        "mu_lex", "sigma_lex", "mu_sem", "sigma_sem", "mu_comp", "sigma_comp",
        "lex_mode", "rouge_measure", "compression_unit", "lemmatize",
        "q_inf_mode", "q_inf_early_stop",
        "classification_mode", "classification_alpha",
    )
    return {k: data.get(k) for k in keys}


@app.get("/calibrations")
async def calibrations_list():
    return {"items": _list_calibration_files(), "dir": str(CALIBRATION_DIR)}


@app.get("/calibrations/{name}")
async def calibration_view(name: str):
    safe = Path(name).name  # защита от path traversal
    target = CALIBRATION_DIR / safe
    if not target.exists() or not target.is_file():
        raise HTTPException(404, f"Файл не найден: {safe}")
    with open(target, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {"name": safe, "data": data}


@app.post("/calibrations/start")
async def calibration_start(req: CalibrateStartRequest):
    """Запускает scripts/calibrate.py в фоне.

    Возвращает {job_id, log_file, output_path}. Прогресс отслеживается
    через GET /calibrations/jobs/{job_id}.
    """
    if not CALIBRATION_DIR.exists():
        CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)

    safe_name = Path(req.output_name).name
    if not safe_name.endswith(".json"):
        safe_name += ".json"
    output_path = CALIBRATION_DIR / safe_name

    cmd = [
        sys.executable,
        str(KGS_ROOT / "scripts" / "calibrate.py"),
        "--config", str(_config_path()),
        "--output", str(output_path),
        "--lex-mode", req.lex_mode,
        "--rouge-measure", req.rouge_measure,
        "--compression-unit", req.compression_unit,
        "--classification-mode", req.classification_mode,
        "--classification-alpha", str(req.classification_alpha),
        "--outlier-tau", str(req.outlier_tau),
    ]
    if req.lemmatize:
        cmd.append("--lemmatize")
    else:
        cmd.append("--no-lemmatize")
    if req.from_db:
        cmd.append("--from-db")
    if req.source:
        cmd += ["--source", req.source]
    if req.tag:
        cmd += ["--tag", req.tag]
    if req.n:
        cmd += ["--n", str(req.n)]
    if req.kfold:
        cmd += ["--kfold", str(req.kfold)]
    if req.bootstrap:
        cmd += ["--bootstrap", str(req.bootstrap)]
    if req.extra_set:
        cmd += ["--set"] + req.extra_set

    job_id = uuid.uuid4().hex[:12]
    log_file = JOBS_DIR / f"calibrate-{job_id}.log"
    pid_file = JOBS_DIR / f"calibrate-{job_id}.pid"
    meta_file = JOBS_DIR / f"calibrate-{job_id}.meta.json"

    log_fp = open(log_file, "w", encoding="utf-8")
    log_fp.write(f"# command: {' '.join(cmd)}\n# started: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
    log_fp.flush()

    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(KGS_ROOT),
            stdout=log_fp,
            stderr=subprocess.STDOUT,
        )
    except Exception as e:  # noqa: BLE001
        log_fp.close()
        raise HTTPException(500, f"Не удалось запустить процесс: {e}")

    pid_file.write_text(str(proc.pid))
    meta_file.write_text(json.dumps({
        "job_id": job_id,
        "kind": "calibrate",
        "cmd": cmd,
        "output": str(output_path),
        "started_at": int(time.time()),
        "pid": proc.pid,
    }, ensure_ascii=False, indent=2))

    return {
        "job_id": job_id,
        "log_file": str(log_file),
        "output": str(output_path),
        "pid": proc.pid,
    }


@app.get("/calibrations/jobs/{job_id}")
async def calibration_job_status(job_id: str, tail: int = 100):
    safe = Path(job_id).name
    log_file = JOBS_DIR / f"calibrate-{safe}.log"
    pid_file = JOBS_DIR / f"calibrate-{safe}.pid"
    meta_file = JOBS_DIR / f"calibrate-{safe}.meta.json"

    if not meta_file.exists():
        raise HTTPException(404, f"Job {safe} не найден")

    meta = json.loads(meta_file.read_text())
    pid = int(pid_file.read_text()) if pid_file.exists() else meta.get("pid")

    # Проверяем, жив ли процесс
    is_running = False
    if pid:
        try:
            os.kill(pid, 0)
            is_running = True
        except OSError:
            is_running = False

    log_lines: list[str] = []
    if log_file.exists():
        with open(log_file, "r", encoding="utf-8", errors="replace") as f:
            all_lines = f.readlines()
        log_lines = all_lines[-tail:] if tail else all_lines

    output_path = Path(meta["output"])
    output_ready = output_path.exists()

    return {
        "job_id": safe,
        "is_running": is_running,
        "output": str(output_path),
        "output_ready": output_ready,
        "log_tail": "".join(log_lines),
        "meta": meta,
    }


# ─────────────────────────────────────────────────────────────────────
# Итеративная генерация (Этап 2)
# ─────────────────────────────────────────────────────────────────────
# Кэш персистентных BERTScorer'ов: энкодер грузится ОДИН раз на процесс KGS.
# Без кэша /iterate перезагружал бы энкодер на КАЖДОЙ итерации — это была главная
# причина ~10x-замедления API против CLI (CLI кэширует scorer, см. scripts/generate.py).
# Ключ — (encoder|lang, device, num_layers).
_BERTSCORER_CACHE: dict = {}


def _get_bertscorer(encoder: str, device: str, num_layers):
    key = (encoder or "lang:ru", device, num_layers)
    scorer = _BERTSCORER_CACHE.get(key)
    if scorer is None:
        try:
            from bert_score import BERTScorer
        except ImportError:
            logger.warning("bert_score не установлен — sem_score=0")
            return None
        if encoder:
            scorer = BERTScorer(model_type=encoder, num_layers=num_layers, device=device)
        else:
            scorer = BERTScorer(lang="ru", device=device)
        _BERTSCORER_CACHE[key] = scorer
        logger.info("BERTScorer создан и закэширован (encoder=%s, device=%s)",
                    encoder or "lang:ru", device)
    return scorer


def _make_bertscore_fn(encoder: str, num_layers=None):
    """Callback (text_a, text_b) -> F1 с ПЕРЕИСПОЛЬЗОВАНИЕМ BERTScorer.

    encoder берётся из калибровочного профиля (calib.encoder), чтобы семантическая
    ось инференса совпадала с тем, как считалась калибровка. Пустой encoder →
    lang='ru' (как считались legacy-профили calib_480*).
    """
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        device = "cpu"

    def _fn(text_a: str, text_b: str) -> float:
        scorer = _get_bertscorer(encoder, device, num_layers)
        if scorer is None:
            return 0.0
        _P, _R, F1 = scorer.score([text_b], [text_a])
        return float(F1[0].item())

    return _fn


@app.post("/iterate")
async def iterate(req: IterateRequest):
    _ensure_model_loaded()

    safe_calib = Path(req.calibration_name).name
    calib_path = CALIBRATION_DIR / safe_calib
    if not calib_path.exists():
        raise HTTPException(404, f"Калибровка не найдена: {safe_calib}")

    from src.diagnostics import CalibrationParams
    from src.iterative_summarizer import iterative_generate, trajectory_to_dict
    from src.prompt_library import Theta

    _expected_encoder = None
    if STATE.cfg is not None and getattr(STATE.cfg, "metrics", None) is not None:
        _expected_encoder = (STATE.cfg.metrics.bertscore_encoder or "").strip() or None
    try:
        # Ф2.3: fail-fast при несовпадении энкодера профиля и инференса.
        calib = CalibrationParams.load(calib_path, expected_encoder=_expected_encoder)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"Невалидная калибровка: {e}")

    # Подготавливаем keywords_ranked
    items = sorted(req.keywords, key=lambda k: -(k.weight or 0.0))
    keywords_ranked = [k.word for k in items if k.word]

    # theta_0
    theta_0 = None
    if req.theta_0:
        try:
            theta_0 = Theta(**{
                k: v for k, v in req.theta_0.items()
                if k in ("instruction", "format", "k", "temperature", "target_words")
            })
        except TypeError as e:
            raise HTTPException(400, f"Некорректные theta_0: {e}")

    cfg = STATE.cfg

    # BERTScore: энкодер из ПРОФИЛЯ калибровки (z_sem согласован с μ/σ);
    # legacy-профиль (encoder=None) → lang='ru'. Scorer кэшируется (один раз).
    _enc = (calib.encoder or "").strip()
    _num_layers = None
    if getattr(cfg, "metrics", None) is not None:
        _num_layers = getattr(cfg.metrics, "bertscore_num_layers", None)
    _bertscore_fn = _make_bertscore_fn(_enc, _num_layers)

    def _generate_fn(document_text, keywords, theta):
        return generate_summary_from_theta(
            STATE.model, STATE.tokenizer,
            document_text=document_text,
            keywords_ranked=keywords,
            theta=theta,
            max_seq_len=cfg.model.max_seq_len,
            enable_thinking=cfg.model.enable_thinking,
        )

    t0 = time.time()
    try:
        result = iterative_generate(
            generate_fn=_generate_fn,
            compute_bertscore_fn=_bertscore_fn,
            document_text=req.text,
            keywords_ranked=keywords_ranked,
            calib_params=calib,
            theta_0=theta_0,
            t_max=req.t_max,
            stagnation_window=req.stagnation_window,
            stagnation_eps=req.stagnation_eps,
        )
    except Exception as e:  # noqa: BLE001
        logger.exception("Ошибка итеративной генерации")
        raise HTTPException(500, f"Iterate failed: {e}")

    elapsed_ms = int((time.time() - t0) * 1000)
    payload = trajectory_to_dict(result)
    payload["model"] = cfg.model.name
    payload["calibration"] = safe_calib
    payload["time_ms"] = elapsed_ms
    return payload


# ─────────────────────────────────────────────────────────────────────
# Промпты диагнозов (Этап 2)
# ─────────────────────────────────────────────────────────────────────
@app.get("/prompts")
async def prompts_get():
    """Возвращает текущие тексты и target_words диагностических промптов
    + список активных override-ключей.
    """
    from src import prompt_library

    overrides = _read_overrides_file()

    return {
        "instructions": dict(prompt_library.INSTRUCTIONS),
        "instruction_default_lengths": dict(prompt_library.INSTRUCTION_DEFAULT_LENGTH),
        "override_file": str(PROMPT_OVERRIDE_FILE),
        "override_active_instructions": list(overrides["instructions"].keys()),
        "override_active_target_words": list(overrides["target_words"].keys()),
    }


@app.put("/prompts")
async def prompts_put(req: PromptsRequest):
    """Сохраняет override-файл и применяет горячо.

    Допустимые ключи — только имена существующих INSTRUCTIONS
    (INSTR_NEUTRAL, INSTR_TERMS, INSTR_PARAPHRASE, INSTR_PRESERVE,
    INSTR_CONCISE, INSTR_EXPAND).
    Пустые поля (instructions={}, target_words={}) сбрасывают override.
    """
    from src import prompt_library

    valid = set(prompt_library.INSTRUCTIONS.keys())
    bad_instr = [k for k in req.instructions if k not in valid]
    bad_tw = [k for k in req.target_words if k not in valid]
    if bad_instr or bad_tw:
        raise HTTPException(
            400,
            f"Неизвестные ключи: instructions={bad_instr}, target_words={bad_tw}. "
            f"Допустимы: {sorted(valid)}",
        )

    PROMPT_OVERRIDE_FILE.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "instructions": dict(req.instructions),
        "target_words": dict(req.target_words),
    }
    with open(PROMPT_OVERRIDE_FILE, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, allow_unicode=True, sort_keys=False)

    applied = _apply_prompt_overrides()
    return {"status": "ok", "applied": applied, "file": str(PROMPT_OVERRIDE_FILE)}
