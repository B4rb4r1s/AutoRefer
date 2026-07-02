"""
Rule-based and ML-based ranking for candidates
"""
from typing import List, Optional
import numpy as np
from ..kwe_types import Candidate
from ..config import WeightsConfig


def normalize_feature(values: List[float]) -> List[float]:
    """
    Min-max normalization to [0, 1]
    """
    if not values:
        return []
    
    min_val = min(values)
    max_val = max(values)
    
    if max_val == min_val:
        return [0.5] * len(values)
    
    return [(v - min_val) / (max_val - min_val) for v in values]


class RuleBasedRanker:
    """Rule-based scoring for candidates"""
    
    def __init__(self, weights: WeightsConfig):
        self.weights = weights
    
    def normalize_features(self, candidates: List[Candidate]) -> None:
        """
        Normalize all features across candidates
        """
        if not candidates:
            return
        
        # Collect feature values
        feature_names = ['tfidf', 'c_value', 'textrank', 'position', 'pos_pattern']
        feature_values = {name: [] for name in feature_names}
        
        for cand in candidates:
            for name in feature_names:
                feature_values[name].append(cand.features.get(name, 0.0))
        
        # Normalize
        normalized = {name: normalize_feature(vals) 
                     for name, vals in feature_values.items()}
        
        # Assign normalized values
        for i, cand in enumerate(candidates):
            for name in feature_names:
                cand.features[f'{name}_norm'] = normalized[name][i]
    
    def compute_score(self, candidate: Candidate) -> float:
        """
        Compute final score for a candidate using weighted sum
        """
        score = 0.0
        
        # TF-IDF component
        tfidf_norm = candidate.features.get('tfidf_norm', 0.0)
        score += self.weights.tfidf * tfidf_norm
        
        # C-value component
        c_value_norm = candidate.features.get('c_value_norm', 0.0)
        score += self.weights.c_value * c_value_norm
        
        # TextRank component
        textrank_norm = candidate.features.get('textrank_norm', 0.0)
        score += self.weights.textrank * textrank_norm
        
        # Position component
        position_norm = candidate.features.get('position_norm', 0.0)
        score += self.weights.position * position_norm
        
        # POS pattern component
        pos_pattern_norm = candidate.features.get('pos_pattern_norm', 0.0)
        score += self.weights.pos_pattern * pos_pattern_norm
        
        # Length penalty (longer phrases slightly penalized)
        length_penalty = self.weights.length_penalty * (candidate.length / 10.0)
        score -= length_penalty
        
        # Clip to [0, 1]
        return max(0.0, min(1.0, score))
    
    def rank_candidates(self, candidates: List[Candidate]) -> List[Candidate]:
        """
        Rank all candidates
        """
        # Normalize features
        self.normalize_features(candidates)
        
        # Compute scores
        for cand in candidates:
            cand.score = self.compute_score(cand)
        
        # Sort by score (descending)
        return sorted(candidates, key=lambda c: c.score, reverse=True)