"""
Configuration module for Keyword Extraction system
"""
from typing import Dict, Optional
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings
import yaml


class WeightsConfig(BaseModel):
    """Feature weights for scoring"""
    tfidf: float = 0.3
    c_value: float = 0.25
    textrank: float = 0.2
    position: float = 0.15
    pos_pattern: float = 0.05
    length_penalty: float = 0.05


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
    
    # Parsing options
    ## Dependency parsing
    ## default=2
    use_dependency_parsing: bool = Field(default=True, description="Use dependency parsing")
    dep_max_depth: int = Field(default=6, description="Max depth for dependency traversal")
    ## NP chunking
    use_np_chunking: bool = Field(default=False, description="Use NP chunking")
    
    # TextRank options
    ## default=True, default=5, default=0.85
    use_textrank: bool = Field(default=True, description="Use TextRank algorithm")
    textrank_window_size: int = Field(default=10, description="TextRank co-occurrence window")
    textrank_damping: float = Field(default=0.85, description="TextRank damping factor")
    
    # C-value
    use_c_value: bool = Field(default=True, description="Compute C-value metric")
    
    # Phase 3: Advanced features
    ## Semantic merging
    use_semantic_merging: bool = Field(default=True, description="Use semantic merging with embeddings")
    embedding_model_path: Optional[str] = Field(default='./MODELS/cc.ru.300.bin', description="Path to FastText model")
    semantic_merge_threshold: float = Field(default=0.95, description="Cosine similarity threshold for merging")
    ## ML ranker
    use_ml_ranker: bool = Field(default=True, description="Use ML-based ranking")
    ml_model_path: Optional[str] = Field(default='./MODELS/ml_ranker.pkl', description="Path to trained ML model")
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
    api_port: int = 8000
    
    # Phase 3 paths
    embedding_model_path: Optional[str] = None
    ml_model_path: Optional[str] = None
    corpus_stats_path: Optional[str] = None
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


def load_config(config_path: Optional[str] = None) -> ExtractionConfig:
    """Load configuration from YAML file or use defaults"""
    if config_path:
        with open(config_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
            return ExtractionConfig(**data)
    return ExtractionConfig()


# Global settings instance
settings = Settings()