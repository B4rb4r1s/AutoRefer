"""
Configuration module for Keyword Extraction system
"""
from typing import Literal, Optional
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
import yaml


class WeightsConfig(BaseModel):
    """Веса признаков ранжирования.

    КАНОН (Ф2.2): четыре признака — TF-IDF, C-value, TextRank, позиционный.
    `pos_pattern` и `length_penalty` НЕ входят в канонический 4-признаковый
    конфиг и по умолчанию ОБНУЛЕНЫ (опциональные, off): pos_pattern фактически
    не вычисляется (даёт константу), а length_penalty искажал ранжирование в
    пользу коротких фраз. Оставлены полями (а не удалены), чтобы не ломать
    rule_based.py и дать возможность включить их экспериментально.
    """
    # --- 4 канонических признака ---
    tfidf: float = 0.3
    c_value: float = 0.25
    textrank: float = 0.2
    position: float = 0.15
    # --- опциональные (deprecated в каноне Главы 4), по умолчанию 0 ---
    pos_pattern: float = 0.0
    length_penalty: float = 0.0


class ExtractionConfig(BaseModel):
    """Main extraction configuration"""
    max_phrase_len: int = Field(default=10, description="Maximum phrase length in tokens")
    min_phrase_len: int = Field(default=1, description="Minimum phrase length")
    ## default=0.1
    score_threshold: float = Field(default=0.1, description="Minimum score to keep candidate")
    ## default=0.5
    stopword_ratio_threshold: float = Field(default=0.5, description="Max stopword ratio in phrase")
    top_k: Optional[int] = Field(default=None, description="Return top K results")
    weights: WeightsConfig = Field(default_factory=WeightsConfig)

    # Нормализация именной группы к согласованному им. падежу: главное слово
    # приводится к начальной форме, прямые определения (amod) согласуются,
    # родительные дополнения сохраняются (использует дерево зависимостей).
    # Результат кладётся в normalized_surface_form.
    normalize_phrases: bool = Field(
        default=True, description="Normalize phrases to agreed nominative form")
    normalize_number: Literal['preserve', 'singular'] = Field(
        default='preserve',
        description="Число головы: preserve — как в тексте; singular — ед. число")

    # Стратегии генерации кандидатов (для абляционного исследования §4).
    # Дефолты = текущее поведение (все включены). Управляются независимо:
    # use_dep_candidates отделён от use_dependency_parsing — можно отключить
    # генерацию по дереву, оставив парсер для нормализации формы.
    use_dep_candidates: bool = Field(
        default=True, description="Кандидаты обходом дерева зависимостей")
    use_single_candidates: bool = Field(
        default=True, description="Кандидаты — одиночные существительные")
    use_ngram_candidates: bool = Field(
        default=True, description="Кандидаты — n-граммы по POS-шаблонам")

    # Parsing options
    ## Dependency parsing
    use_dependency_parsing: bool = Field(default=True, description="Use dependency parsing")
    ## Глубина рекурсивного обхода дерева зависимостей (бриф §3.1): рабочий
    ## диапазон 1–10; исторически была жёстко зашита =2, канонический дефолт 6.
    dep_max_depth: int = Field(default=6, ge=1, le=10,
                               description="Max depth for dependency traversal (1-10)")
    ## NP chunking
    use_np_chunking: bool = Field(default=False, description="Use NP chunking")
    
    # TextRank options
    ## default=True, default=5, default=0.85
    use_textrank: bool = Field(default=True, description="Use TextRank algorithm")
    textrank_window_size: int = Field(default=10, description="TextRank co-occurrence window")
    textrank_damping: float = Field(default=0.85, description="TextRank damping factor")
    
    # C-value
    use_c_value: bool = Field(default=True, description="Compute C-value metric")
    
    # Phase 3: Advanced features — ОПЦИОНАЛЬНЫЕ надстройки над 4-признаковым ядром.
    ## Семантическое слияние (fastText): дедупликация близких терминов в postproc.
    ## Опционально. semantic_merge_threshold — порог косинусной близости: термины
    ## с cos-sim ≥ threshold считаются дубликатами и сливаются (0.95 — консервативно,
    ## сливает только почти-идентичные формы; ниже порог — агрессивнее слияние).
    use_semantic_merging: bool = Field(default=True, description="Semantic merge of near-duplicate terms (optional)")
    ## Бэкенд эмбеддингов: 'fasttext' (канон, cc.ru.300.bin по embedding_model_path)
    ## или 'transformers' (русскоязычный BERT по embedding_model_name, напр.
    ## cointegrated/rubert-tiny2 / ai-forever/ruBert-base). Выбор — при запуске.
    embedding_backend: Literal['fasttext', 'transformers'] = Field(
        default='fasttext', description="Embedding backend for semantic merge")
    embedding_model_path: Optional[str] = Field(default='./MODELS/cc.ru.300.bin', description="Path to FastText model (fasttext backend)")
    embedding_model_name: str = Field(default='cointegrated/rubert-tiny2', description="HF model name (transformers backend)")
    semantic_merge_threshold: float = Field(default=0.95, ge=0.0, le=1.0, description="Cosine sim threshold for merging near-duplicate terms (canon 0.95)")
    ## ML-ранжировщик: ОПЦИОНАЛЬНАЯ замена rule-based ранжера (LightGBM). По умолчанию
    ## ВЫКЛ — канон Главы 4 = 4-признаковый rule-based ранжер. Включается явно вместе
    ## с валидным ml_model_path (иначе сервис всё равно откатывается на rule-based).
    use_ml_ranker: bool = Field(default=False, description="ML-based ranking (optional, off by default)")
    ml_model_path: Optional[str] = Field(default='./MODELS/ml_ranker.pkl', description="Path to trained ML model (optional)")
    ## Corpus stats
    corpus_stats_path: Optional[str] = Field(default='./MODELS/corpus_stats.json', description="Path to corpus statistics")
    
    # Stopwords
    stopwords: list[str] = Field(default_factory=lambda: [
        'и', 'в', 'на', 'с', 'по', 'для', 'к', 'у', 'о', 'от', 'из', 'как',
        'а', 'но', 'или', 'же', 'бы', 'ли', 'не', 'ни', 'то', 'это', 'за'
    ])
    
    # POS patterns for valid phrases
    valid_pos_patterns: list[str] = Field(default_factory=lambda: [
        'NOUN',
        'PROPN',
        'NOUN NOUN',
        'ADJ NOUN',
        'NOUN NOUN NOUN',
        'ADJ NOUN NOUN',
        'NOUN ADJ NOUN',
        'ADJ ADJ NOUN',
        'NOUN ADP NOUN',
        'NOUN ADP PROPN',
    ])

    # Candidate validation options
    use_candidate_validation: bool = Field(default=True, description="Use candidate validation rules")
    validator_min_token_length: int = Field(default=2, description="Minimum token length (except abbreviations)")
    validator_max_consecutive_stopwords: int = Field(default=2, description="Max consecutive stopwords in phrase")
    validator_allow_single_adj: bool = Field(default=False, description="Allow single adjectives as keywords")


class Settings(BaseSettings):
    """Application settings"""
    model_dir: str = "./MODELS"
    log_level: str = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8008  # канон KWE (см. docker-compose, KWE_URL=http://kwe:8008)
    
    # Phase 3 paths
    embedding_model_path: Optional[str] = None
    ml_model_path: Optional[str] = None
    corpus_stats_path: Optional[str] = None

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


def load_config(config_path: Optional[str] = None) -> ExtractionConfig:
    """Load configuration from YAML file or use defaults"""
    if config_path:
        with open(config_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
            return ExtractionConfig(**data)
    return ExtractionConfig()


# Global settings instance
settings = Settings()