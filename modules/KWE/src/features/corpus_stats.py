"""
Corpus-level statistics for IDF computation
"""
import pickle
import json
import math
from typing import Dict, List, Set
from pathlib import Path
from collections import defaultdict, Counter
import logging

from ..kwe_types import Token, Candidate

from ..utils.logging import get_logger
logger = get_logger(__name__)


class CorpusStatistics:
    """
    Store and compute corpus-level statistics
    """
    
    def __init__(self):
        self.doc_count = 0  # Total number of documents
        self.term_doc_freq = defaultdict(int)  # term -> number of docs containing it
        self.term_total_freq = defaultdict(int)  # term -> total occurrences
        self.doc_lengths = []  # List of document lengths
    
    def add_document(self, sentences: List[List[Token]], candidates: List[Candidate] = None):
        """
        Add document to corpus statistics
        
        Args:
            sentences: Document sentences (tokenized)
            candidates: Optional - pre-extracted candidates
        """
        self.doc_count += 1
        
        # Document length
        doc_len = sum(len(sent) for sent in sentences)
        self.doc_lengths.append(doc_len)
        
        # Extract terms (lemma n-grams)
        terms_in_doc = set()
        
        # Single words
        for sent_tokens in sentences:
            for token in sent_tokens:
                if token.pos in ['NOUN', 'PROPN', 'ADJ'] and not token.is_stopword:
                    term = token.lemma.lower()
                    terms_in_doc.add(term)
                    self.term_total_freq[term] += 1
        
        # Multi-word terms from candidates
        if candidates:
            for cand in candidates:
                term = ' '.join(cand.canonical_lemmas)
                if term not in terms_in_doc:  # Count each term once per doc
                    terms_in_doc.add(term)
                self.term_total_freq[term] += 1
        else:
            # Extract n-grams if no candidates provided
            # Valid POS tags for terms (exclude punctuation, symbols, etc.)
            valid_pos = {'NOUN', 'PROPN', 'ADJ', 'VERB', 'NUM', 'ADP'}

            for sent_tokens in sentences:
                for n in range(2, 6):  # 2-5 word phrases
                    for i in range(len(sent_tokens) - n + 1):
                        ngram = sent_tokens[i:i+n]

                        # All tokens must have valid POS (no punctuation/symbols)
                        if not all(t.pos in valid_pos for t in ngram):
                            continue

                        # Must contain at least one noun
                        if not any(t.pos in ['NOUN', 'PROPN'] for t in ngram):
                            continue

                        term = ' '.join([t.lemma.lower() for t in ngram])
                        if term not in terms_in_doc:
                            terms_in_doc.add(term)
                        self.term_total_freq[term] += 1
        
        # Update document frequency
        for term in terms_in_doc:
            self.term_doc_freq[term] += 1
    
    def get_idf(self, term: str) -> float:
        """
        Get IDF for a term
        
        Args:
            term: Term (can be single word or phrase lemmas joined by space)
            
        Returns:
            IDF score
        """
        if self.doc_count == 0:
            return 1.0
        
        df = self.term_doc_freq.get(term, 0)
        
        if df == 0:
            # Term not seen in corpus - return high IDF (novel term)
            return math.log((self.doc_count + 1) / 1.0)
        
        # Standard IDF formula with smoothing
        idf = math.log((self.doc_count + 1) / (df + 1))
        return idf
    
    def get_idf_for_candidate(self, candidate: Candidate) -> float:
        """
        Get IDF for a candidate phrase
        
        Args:
            candidate: Candidate object
            
        Returns:
            IDF score
        """
        term = ' '.join(candidate.canonical_lemmas)
        return self.get_idf(term)
    
    def get_avg_doc_length(self) -> float:
        """Get average document length in tokens"""
        if not self.doc_lengths:
            return 0.0
        return sum(self.doc_lengths) / len(self.doc_lengths)
    
    def get_statistics(self) -> Dict:
        """
        Get summary statistics
        
        Returns:
            Dictionary with corpus stats
        """
        return {
            'doc_count': self.doc_count,
            'unique_terms': len(self.term_doc_freq),
            'total_terms': sum(self.term_total_freq.values()),
            'avg_doc_length': self.get_avg_doc_length(),
            'top_terms': self.get_top_terms(20)
        }
    
    def get_top_terms(self, k: int = 20) -> List[tuple]:
        """
        Get top K most frequent terms
        
        Args:
            k: Number of terms to return
            
        Returns:
            List of (term, frequency) tuples
        """
        sorted_terms = sorted(
            self.term_total_freq.items(),
            key=lambda x: x[1],
            reverse=True
        )
        return sorted_terms[:k]
    
    def save(self, path: str):
        """
        Save corpus statistics to file
        
        Args:
            path: Path to save file (.pkl or .json)
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        if path.suffix == '.pkl':
            with open(path, 'wb') as f:
                pickle.dump(self, f)
            logger.info(f"Saved corpus stats to {path}")
        elif path.suffix == '.json':
            data = {
                'doc_count': self.doc_count,
                'term_doc_freq': dict(self.term_doc_freq),
                'term_total_freq': dict(self.term_total_freq),
                'doc_lengths': self.doc_lengths
            }
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            logger.info(f"Saved corpus stats to {path}")
        else:
            raise ValueError(f"Unsupported format: {path.suffix}")
    
    @classmethod
    def load(cls, path: str) -> 'CorpusStatistics':
        """
        Load corpus statistics from file
        
        Args:
            path: Path to load from
            
        Returns:
            CorpusStatistics instance
        """
        path = Path(path)
        
        if not path.exists():
            logger.warning(f"Corpus stats file not found: {path}")
            return cls()
        
        if path.suffix == '.pkl':
            with open(path, 'rb') as f:
                stats = pickle.load(f)
            logger.info(f"Loaded corpus stats from {path}")
            return stats
        elif path.suffix == '.json':
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            stats = cls()
            stats.doc_count = data['doc_count']
            stats.term_doc_freq = defaultdict(int, data['term_doc_freq'])
            stats.term_total_freq = defaultdict(int, data['term_total_freq'])
            stats.doc_lengths = data['doc_lengths']
            logger.info(f"Loaded corpus stats from {path}")
            return stats
        else:
            raise ValueError(f"Unsupported format: {path.suffix}")
    
    def merge(self, other: 'CorpusStatistics'):
        """
        Merge another CorpusStatistics into this one
        
        Args:
            other: Another CorpusStatistics instance
        """
        self.doc_count += other.doc_count
        self.doc_lengths.extend(other.doc_lengths)
        
        for term, freq in other.term_doc_freq.items():
            self.term_doc_freq[term] += freq
        
        for term, freq in other.term_total_freq.items():
            self.term_total_freq[term] += freq
        
        logger.info(f"Merged corpus stats: now {self.doc_count} documents")


def build_corpus_statistics(documents: List, service) -> CorpusStatistics:
    """
    Build corpus statistics from a collection of documents
    
    Args:
        documents: List of Document objects or text files
        service: KeywordExtractionService instance (for tokenization/morphology)
        
    Returns:
        CorpusStatistics object
    """
    from ..kwe_types import Document
    
    stats = CorpusStatistics()
    
    logger.info(f"Building corpus statistics from {len(documents)} documents...")
    
    for i, doc in enumerate(documents):
        if isinstance(doc, str):
            # Treat as text
            doc = Document(doc_id=f"doc_{i}", text=doc)
        
        # Tokenize and analyze
        normalized_text, sentences = service.tokenizer.process_document(doc.text)
        sentences_tokens = service.tokenizer.tokenize_sentences(sentences)
        analyzed_sentences = service.morph.analyze_sentences(sentences_tokens)
        
        # Add to stats
        stats.add_document(analyzed_sentences)
        
        if (i + 1) % 10 == 0:
            logger.info(f"Processed {i + 1}/{len(documents)} documents")
    
    logger.info(f"✓ Corpus statistics built: {stats.get_statistics()}")
    
    return stats