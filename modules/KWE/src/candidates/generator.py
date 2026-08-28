"""
Candidate generation module
"""
from typing import List, Set, Optional
from ..kwe_types import Token, Candidate
from ..config import ExtractionConfig

from ..utils.logging import get_logger
logger = get_logger(__name__)

# Allowed dependency relations for term extraction
ALLOWED_DEP_RELS = {
    'amod',      # adjectival modifier
    'nmod',      # nominal modifier  
    'compound',  # compound
    'nummod',    # numeric modifier
    'case',      # case (prepositions)
    'flat',      # flat multiword
    'fixed',     # fixed multiword
    'appos',     # apposition
    
    # 'conj',      # conjunction
    # 'cc',        # coordinating conjunction
}


def is_noun_like(token: Token) -> bool:
    """Check if token is noun-like"""
    return token.pos in {'NOUN', 'PROPN'}


def check_pos_pattern(tokens: List[Token], valid_patterns: List[str]) -> bool:
    """
    Check if token sequence matches any valid POS pattern
    """
    pos_seq = ' '.join([t.pos for t in tokens])
    return pos_seq in valid_patterns


def contains_noun(tokens: List[Token]) -> bool:
    """Check if token sequence contains at least one noun"""
    return any(is_noun_like(t) for t in tokens)


class CandidateGenerator:
    """Generate keyword candidates"""
    
    def __init__(self, config: ExtractionConfig):
        self.config = config
    
    def generate_single_word_candidates(self, tokens: List[Token]) -> List[Candidate]:
        """
        Generate single-word candidates (nouns and proper nouns)
        """
        candidates = []
        for token in tokens:
            if is_noun_like(token) and not token.is_stopword:
                cand = Candidate(
                    tokens=[token],
                    canonical_lemmas=[token.lemma.lower()],
                    normalized_surface=token.text,
                    origin={'single'}
                )
                candidates.append(cand)
        return candidates
    
    def generate_ngram_candidates(self, tokens: List[Token], n: int) -> List[Candidate]:
        """
        Generate n-gram candidates with POS filtering
        """
        candidates = []
        
        for i in range(len(tokens) - n + 1):
            ngram = tokens[i:i+n]
            
            # Filter: must contain at least one noun
            if not contains_noun(ngram):
                continue
            
            # Filter: check POS pattern
            if not check_pos_pattern(ngram, self.config.valid_pos_patterns):
                continue
            
            # Filter: stopword ratio
            stopword_count = sum(1 for t in ngram if t.is_stopword)
            if stopword_count / n > self.config.stopword_ratio_threshold:
                continue
            
            # Create candidate
            lemmas = [t.lemma.lower() for t in ngram]
            surface = ' '.join([t.text for t in ngram])
            
            cand = Candidate(
                tokens=list(ngram),
                canonical_lemmas=lemmas,
                normalized_surface=surface,
                origin={'ngram'}
            )
            candidates.append(cand)
        
        return candidates
    
    def collect_dependents(self, head_token: Token, all_tokens: List[Token], 
                          max_depth: int = 2) -> List[Token]:
        """
        Collect tokens dependent on head_token recursively
        
        Args:
            head_token: The head token
            all_tokens: All tokens in sentence
            max_depth: Maximum recursion depth
            
        Returns:
            List of dependent tokens
        """
        if head_token.head is None:
            return []
        
        dependents = []
        
        def recurse(token_id: int, depth: int):
            if depth >= max_depth:
                return
            
            for tok in all_tokens:
                if tok.head == token_id and tok.dep_rel in ALLOWED_DEP_RELS:
                    dependents.append(tok)
                    recurse(tok.token_id, depth + 1)
        
        recurse(head_token.token_id, 0)
        return dependents
    
    def generate_dependency_based_candidates(self, tokens: List[Token]) -> List[Candidate]:
        """
        Generate candidates using dependency relations
        Extract noun phrases by following dependency arcs from noun heads
        """
        candidates = []
        
        # Check if dependency info is available
        if not any(t.head is not None for t in tokens):
            return candidates
        
        for token in tokens:
            if not is_noun_like(token):
                continue
            
            # Collect dependents (глубина обхода дерева зависимостей — из конфига,
            # ранее была жёстко зашита =2; см. ExtractionConfig.dep_max_depth)
            deps = self.collect_dependents(
                token, tokens, max_depth=self.config.dep_max_depth,
            )
            
            if not deps:
                continue  # Will be captured as single-word
            
            # Create phrase from head + dependents
            phrase_tokens = [token] + deps

            # Sort by position in sentence
            phrase_tokens.sort(key=lambda t: t.token_id)

            # Filter by length
            if len(phrase_tokens) > self.config.max_phrase_len:
                continue
            
            # Check stopword ratio
            stopword_count = sum(1 for t in phrase_tokens if t.is_stopword)
            if stopword_count / len(phrase_tokens) > self.config.stopword_ratio_threshold:
                continue
            
            # Create candidate
            lemmas = [t.lemma.lower() for t in phrase_tokens]
            surface = ' '.join([t.text for t in phrase_tokens])
            
            cand = Candidate(
                tokens=phrase_tokens,
                canonical_lemmas=lemmas,
                normalized_surface=surface,
                origin={'dep'}
            )
            candidates.append(cand)
        
        return candidates
    
    def generate_from_chunks(self, chunks) -> List[Candidate]:
        """
        Generate candidates from NP chunks
        
        Args:
            chunks: List of NPChunk objects
            
        Returns:
            List of candidates
        """
        candidates = []
        
        for chunk in chunks:
            # Filter by length
            if chunk.length > self.config.max_phrase_len or chunk.length < 2:
                continue
            
            # Check contains noun
            if not contains_noun(chunk.tokens):
                continue
            
            # Check stopword ratio
            stopword_count = sum(1 for t in chunk.tokens if t.is_stopword)
            if stopword_count / chunk.length > self.config.stopword_ratio_threshold:
                continue
            
            # Create candidate
            lemmas = [t.lemma.lower() for t in chunk.tokens]
            surface = ' '.join([t.text for t in chunk.tokens])
            
            cand = Candidate(
                tokens=list(chunk.tokens),
                canonical_lemmas=lemmas,
                normalized_surface=surface,
                origin={'chunk'}
            )
            candidates.append(cand)
        
        return candidates
    
    def generate_from_sentence(self, tokens: List[Token], chunks=None) -> List[Candidate]:
        """
        Generate all candidates from a sentence
        
        Args:
            tokens: Sentence tokens (with dependency info if available)
            chunks: Optional NP chunks from chunker
        """
        candidates = []

        # Стратегии генерации переключаются независимо (абляция §4);
        # дефолты — все включены (текущее поведение).

        # Single-word candidates
        if self.config.use_single_candidates:
            candidates.extend(self.generate_single_word_candidates(tokens))

        # Dependency-based candidates (if dependency info available)
        if self.config.use_dep_candidates and any(t.head is not None for t in tokens):
            candidates.extend(self.generate_dependency_based_candidates(tokens))

        # Chunk-based candidates
        if chunks:
            candidates.extend(self.generate_from_chunks(chunks))

        # N-gram candidates (as fallback/supplement)
        if self.config.use_ngram_candidates:
            for n in range(2, min(self.config.max_phrase_len + 1, len(tokens) + 1)):
                candidates.extend(self.generate_ngram_candidates(tokens, n))

        return candidates
    
    def generate_from_document(self, sentences: List[List[Token]], 
                              sentence_chunks: Optional[List] = None) -> List[Candidate]:
        """
        Generate all candidates from document
        
        Args:
            sentences: List of sentence token lists
            sentence_chunks: Optional list of chunk lists (one per sentence)
        """
        all_candidates = []
        
        for i, sent_tokens in enumerate(sentences):
            chunks = sentence_chunks[i] if sentence_chunks else None
            candidates = self.generate_from_sentence(sent_tokens, chunks)
            all_candidates.extend(candidates)
        
        logger.info(f"Candidates have been generated ({len(all_candidates)} candidates).")
        return all_candidates
    
    def deduplicate_candidates(self, candidates: List[Candidate]) -> List[Candidate]:
        """
        Remove duplicate candidates based on lemma key
        Merge origins for duplicates
        """
        unique_map = {}
        dups = 0
        for cand in candidates:
            key = cand.lemma_key
            if key not in unique_map:
                unique_map[key] = cand
            else:
                # Merge origins
                unique_map[key].origin.update(cand.origin)
                dups += 1
        
        # logger.info(f"Duplicate candidates have been removed ({dups}: duplicates).")
        return list(unique_map.values())