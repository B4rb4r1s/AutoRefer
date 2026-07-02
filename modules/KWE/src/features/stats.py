"""
Statistical features computation
"""
import math
import numpy as np
from typing import List, Dict
from collections import Counter
from ..kwe_types import Token, Candidate


class FeatureComputer:
    """Compute features for candidates"""

    def __init__(self):
        self.doc_lemmas = []
        self.total_tokens = 0
        self.ngram_counts = {}  # Pre-computed n-gram frequencies

    def initialize_from_document(self, sentences: List[List[Token]]):
        """
        Initialize document-level statistics with pre-computed n-gram index
        """
        self.doc_lemmas = []
        self.total_tokens = 0
        self.ngram_counts = {}

        # Build lemma list and n-gram index per sentence (don't cross sentence boundaries)
        for sent_tokens in sentences:
            sent_lemmas = []
            for token in sent_tokens:
                lemma = token.lemma.lower()
                self.doc_lemmas.append(lemma)
                sent_lemmas.append(lemma)
                self.total_tokens += 1

            # Pre-compute n-gram counts within this sentence
            for n in range(1, 6):
                for i in range(len(sent_lemmas) - n + 1):
                    ngram = tuple(sent_lemmas[i:i + n])
                    self.ngram_counts[ngram] = self.ngram_counts.get(ngram, 0) + 1

    def compute_tf(self, candidate: Candidate) -> float:
        """
        Compute term frequency using pre-computed index (O(1) lookup)
        """
        lemma_seq = tuple(candidate.canonical_lemmas)

        # Use pre-computed index if available
        if lemma_seq in self.ngram_counts:
            return float(self.ngram_counts[lemma_seq])

        # Fallback for longer sequences (>5 words)
        if len(lemma_seq) > 5:
            count = 0
            for i in range(len(self.doc_lemmas) - len(lemma_seq) + 1):
                if tuple(self.doc_lemmas[i:i + len(lemma_seq)]) == lemma_seq:
                    count += 1
            return float(count)

        return 0.0
    
    def compute_tf_normalized(self, tf: float) -> float:
        """
        Normalize TF by document length
        """
        if self.total_tokens == 0:
            return 0.0
        return tf / self.total_tokens
    
    def compute_idf(self, candidate: Candidate, corpus_stats: Dict = None) -> float:
        """
        Compute IDF (inverse document frequency)
        
        Args:
            candidate: Candidate phrase
            corpus_stats: Optional dict mapping lemma_key -> IDF value
        
        Returns:
            IDF score
        """
        # If corpus stats provided, use them
        if corpus_stats and candidate.lemma_key in corpus_stats:
            return corpus_stats[candidate.lemma_key]
        
        # Default IDF heuristic: longer terms are more specific
        # Single words get lower IDF, longer phrases get higher
        base_idf = 1.0 + (0.3 * (candidate.length - 1))
        
        # Boost for proper nouns (likely to be important terms)
        if any(t.pos == 'PROPN' for t in candidate.tokens):
            base_idf *= 1.5
        
        # Boost for abbreviations
        if any(t.is_abbr for t in candidate.tokens):
            base_idf *= 1.3
        
        return base_idf
    
    def compute_position_score(self, candidate: Candidate, total_chars: int) -> float:
        """
        Compute position-based score
        Terms appearing earlier in document get higher scores
        """
        if total_chars == 0:
            return 0.5
        
        start_pos = candidate.tokens[0].start_char
        # Normalize to [0, 1], then invert (earlier = higher score)
        normalized_pos = start_pos / total_chars
        
        # Use exponential decay: terms in first 20% get ~1.0, later terms decay
        position_score = math.exp(-3 * normalized_pos)
        
        return position_score
    
    def compute_pos_pattern_score(self, candidate: Candidate) -> float:
        """
        Score based on POS pattern quality
        """
        pos_seq = [t.pos for t in candidate.tokens]
        
        # Ideal patterns get higher scores
        if pos_seq == ['NOUN']:
            return 0.7
        elif pos_seq == ['PROPN']:
            return 0.9
        elif pos_seq == ['ADJ', 'NOUN']:
            return 0.9
        elif pos_seq == ['NOUN', 'NOUN']:
            return 0.8
        elif 'NOUN' in pos_seq or 'PROPN' in pos_seq:
            # Contains noun - moderate score
            noun_count = sum(1 for p in pos_seq if p in ['NOUN', 'PROPN'])
            return 0.5 + (0.2 * noun_count / len(pos_seq))
        else:
            return 0.3
    
    def compute_all_features(self, candidates: List[Candidate], total_chars: int, 
                            corpus_stats: Dict = None) -> None:
        """
        Compute all features for all candidates
        """
        for cand in candidates:
            # TF
            tf = self.compute_tf(cand)
            cand.features['tf'] = tf
            cand.features['tf_norm'] = self.compute_tf_normalized(tf)
            
            # IDF
            idf = self.compute_idf(cand, corpus_stats)
            cand.features['idf'] = idf
            
            # TF-IDF
            cand.features['tfidf'] = tf * idf
            
            # Position
            cand.features['position'] = self.compute_position_score(cand, total_chars)
            
            # POS pattern
            cand.features['pos_pattern'] = self.compute_pos_pattern_score(cand)
            
            # Length penalty (longer phrases penalized slightly)
            cand.features['length'] = float(cand.length)
    
    def compute_c_value(self, candidates: List[Candidate]) -> None:
        """
        Compute C-value for multi-word terms
        C-value measures termhood by considering nested terms
        
        Formula: C-value(a) = log2(|a|) * freq(a)  if a is not nested
                             = log2(|a|) * (freq(a) - (1/P(Ta)) * sum(freq(b)))  if nested
        
        where |a| is term length, P(Ta) is number of longer terms containing a
        """
        import math
        from collections import defaultdict

        # Build nesting structure efficiently
        # Group candidates by length for faster lookup
        nested_in = defaultdict(list)

        # Sort candidates by length (shorter first) for efficient nesting check
        by_length = defaultdict(list)
        for cand in candidates:
            by_length[cand.length].append(cand)

        lengths = sorted(by_length.keys())

        # For each candidate, only check longer candidates (not all)
        for length in lengths:
            for cand in by_length[length]:
                lemma_key = cand.lemma_key

                # Only check candidates that are longer
                for longer_len in lengths:
                    if longer_len <= length:
                        continue
                    for other in by_length[longer_len]:
                        if lemma_key in other.lemma_key:
                            nested_in[lemma_key].append(other)
        
        # Compute C-value for each candidate
        # Using log2(length + 1) to properly reward multi-word terms:
        # length=1: log2(2)=1.0, length=2: log2(3)≈1.58, length=3: log2(4)=2.0
        #  then make length_factor square to prioritize multi word constructions
        for cand in candidates:
            length = cand.length
            freq = cand.features.get('tf', 1.0)
            
            ### default power - 2
            length_factor = math.log2(length + 1) ** 3 

            lemma_key = cand.lemma_key
            containing_terms = nested_in.get(lemma_key, [])

            if not containing_terms:
                # Not nested in any longer term
                c_val = length_factor * freq
            else:
                # Nested in longer terms - penalize based on containing terms
                sum_freq = sum(c.features.get('tf', 1.0) for c in containing_terms)
                avg_freq = sum_freq / len(containing_terms)
                c_val = length_factor * (freq - avg_freq)
                c_val = max(0, c_val)  # Ensure non-negative

            cand.features['c_value'] = c_val