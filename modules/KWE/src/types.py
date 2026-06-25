"""
Core data structures for keyword extraction
"""
from typing import List, Dict, Set, Optional
from dataclasses import dataclass, field
from pydantic import BaseModel


@dataclass
class Token:
    """Single token with linguistic information"""
    text: str
    lemma: str
    pos: str  # UPOS tag
    start_char: int
    end_char: int
    sent_id: int
    token_id: int
    is_stopword: bool = False
    is_abbr: bool = False
    contains_hyphen: bool = False
    head: Optional[int] = None  # Index of head token (-1 for root)
    dep_rel: Optional[str] = None  # Dependency relation
    
    def __hash__(self):
        return hash((self.text, self.start_char, self.end_char))


@dataclass
class Candidate:
    """Keyword/keyphrase candidate"""
    tokens: List[Token]
    canonical_lemmas: List[str]
    normalized_surface: str
    origin: Set[str] = field(default_factory=set)
    features: Dict[str, float] = field(default_factory=dict)
    score: float = 0.0
    
    @property
    def length(self) -> int:
        return len(self.tokens)
    
    @property
    def lemma_key(self) -> str:
        """Unique key based on lemmas for deduplication"""
        return " ".join(self.canonical_lemmas)
    
    @property
    def text_span(self) -> tuple:
        """Character span in original text"""
        if not self.tokens:
            return (0, 0)
        return (self.tokens[0].start_char, self.tokens[-1].end_char)


@dataclass
class Document:
    """Input document"""
    doc_id: str
    text: str
    meta: Dict = field(default_factory=dict)


class ExtractRequest(BaseModel):
    """API request model"""
    doc_id: Optional[str] = None
    text: str
    meta: Optional[Dict] = None
    config_overrides: Optional[Dict] = None


class KeywordOutput(BaseModel):
    """Single keyword in output"""
    surface_form: str
    normalized_surface_form: str
    canonical_lemma_form: List[str]
    tokens: List[Dict]
    origin: List[str]
    score: float
    features: Dict[str, float]


class ExtractionOutput(BaseModel):
    """Final extraction output"""
    doc_id: str
    keywords: List[KeywordOutput]
    processing_meta: Dict


class KEError(Exception):
    """Base exception for keyword extraction errors"""
    pass