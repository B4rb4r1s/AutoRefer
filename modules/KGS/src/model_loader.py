"""
model_loader.py — Загрузка LLM и токенизатора для KGS.

Поддерживает любые модели с chat template из HuggingFace:
  - Qwen2.5-7B-Instruct
  - Qwen3-8B
  - gemma-3-4b-it
  - T-lite-instruct-0.1
  - YandexGPT-5-Lite-8B-instruct
  - GigaChat3-10B-A1.8B-bf16
  и другие.
"""

from __future__ import annotations

import logging
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import Config

logger = logging.getLogger(__name__)

TORCH_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def _detect_attn_implementation() -> str:
    """Определяет лучшую реализацию attention для текущего оборудования."""
    try:
        import flash_attn  # noqa: F401
        if torch.cuda.is_available():
            capability = torch.cuda.get_device_capability()
            if capability[0] >= 8:
                logger.info("Attention: flash_attention_2 (capability %d.%d)", *capability)
                return "flash_attention_2"
    except ImportError:
        pass

    if hasattr(torch.nn.functional, "scaled_dot_product_attention"):
        logger.info("Attention: sdpa")
        return "sdpa"

    logger.info("Attention: eager (fallback)")
    return "eager"


def _resolve_cache_dir(cache_dir: str) -> str:
    """Преобразует относительный cache_dir в абсолютный путь.

    Также устанавливает HF_HOME / HF_HUB_CACHE, чтобы ВСЕ операции
    HuggingFace (загрузка, логи, xet) использовали локальный кэш,
    а не ~/.cache/huggingface/ (к которому может не быть прав).
    """
    if not os.path.isabs(cache_dir):
        project_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..")
        )
        cache_dir = os.path.join(project_root, cache_dir)
    os.makedirs(cache_dir, exist_ok=True)

    # Перенаправляем весь HuggingFace-кэш в локальную директорию
    os.environ["HF_HOME"] = cache_dir
    os.environ["HF_HUB_CACHE"] = cache_dir
    os.environ["TRANSFORMERS_CACHE"] = cache_dir

    return cache_dir


def load_tokenizer(cfg: Config) -> AutoTokenizer:
    """Загружает токенизатор."""
    cache_dir = _resolve_cache_dir(cfg.model.cache_dir)

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model.name,
        trust_remote_code=True,
        padding_side="left",
        cache_dir=cache_dir,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    logger.info(
        "Tokenizer загружен: %s (vocab_size=%d)",
        cfg.model.name, tokenizer.vocab_size,
    )
    return tokenizer


def load_model(cfg: Config) -> AutoModelForCausalLM:
    """Загружает модель для инференса."""
    dtype = TORCH_DTYPE_MAP.get(cfg.model.torch_dtype, torch.bfloat16)
    cache_dir = _resolve_cache_dir(cfg.model.cache_dir)

    logger.info("Загрузка модели %s (dtype=%s)...", cfg.model.name, cfg.model.torch_dtype)

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.name,
        torch_dtype=dtype,
        trust_remote_code=True,
        device_map="auto",
        attn_implementation=_detect_attn_implementation(),
        cache_dir=cache_dir,
    )
    model.eval()

    device = next(model.parameters()).device
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(
        "Модель загружена: %s, %.1fB params, device=%s",
        cfg.model.name, total_params / 1e9, device,
    )
    return model
