"""
Post-processing: filtering, deduplication, and semantic merging
"""
from typing import List, Dict
from collections import defaultdict
from ..kwe_types import Candidate
from ..config import ExtractionConfig

from ..utils.logging import get_logger
logger = get_logger(__name__)


def filter_by_score(candidates: List[Candidate], threshold: float) -> List[Candidate]:
    """
    Filter candidates by minimum score threshold
    """
    return [c for c in candidates if c.score >= threshold]


def filter_by_stopword_ratio(candidates: List[Candidate], threshold: float) -> List[Candidate]:
    """
    Filter candidates with too many stopwords
    """
    filtered = []
    for cand in candidates:
        stopword_count = sum(1 for t in cand.tokens if t.is_stopword)
        ratio = stopword_count / cand.length if cand.length > 0 else 0
        if ratio <= threshold:
            filtered.append(cand)
    return filtered


def group_by_lemma_key(candidates: List[Candidate]) -> Dict[str, List[Candidate]]:
    """
    Group candidates by their lemma key
    """
    groups = defaultdict(list)
    for cand in candidates:
        groups[cand.lemma_key].append(cand)
    return groups


def merge_group(group: List[Candidate]) -> Candidate:
    """
    Merge a group of candidates with same lemmas
    Keep the one with highest score, merge origins
    """
    # Sort by score
    sorted_group = sorted(group, key=lambda c: c.score, reverse=True)
    best = sorted_group[0]
    
    # Merge origins from all candidates in group
    all_origins = set()
    for cand in group:
        all_origins.update(cand.origin)
    best.origin = all_origins
    
    # Average TF across variants
    avg_tf = sum(c.features.get('tf', 0) for c in group) / len(group)
    best.features['tf'] = avg_tf
    
    return best


class PostProcessor:
    """Post-processing pipeline"""
    
    def __init__(self, config: ExtractionConfig):
        self.config = config
    
    def semantic_merge(self, candidates: List[Candidate],
                      embedding_model=None,
                      threshold: float = None) -> List[Candidate]:
        """
        Merge semantically similar candidates

        Args:
            candidates: List of candidates
            embedding_model: EmbeddingModel instance (optional)
            threshold: Cosine similarity threshold for merging;
                       по умолчанию — из конфига (канон 0.95)

        Returns:
            Merged candidates
        """
        if threshold is None:
            threshold = self.config.semantic_merge_threshold
        if not embedding_model or not embedding_model.is_available():
            return candidates
        
        if not candidates:
            return candidates
        
        # Compute embeddings if not present
        for cand in candidates:
            if 'embedding' not in cand.features:
                vec = embedding_model.get_phrase_vector(cand)
                if vec is not None:
                    cand.features['embedding'] = vec
        
        # Filter candidates with embeddings
        candidates_with_emb = [c for c in candidates if 'embedding' in c.features]
        candidates_without_emb = [c for c in candidates if 'embedding' not in c.features]
        
        if not candidates_with_emb:
            return candidates
        
        # Greedy clustering by similarity
        merged = []
        used = set()
        
        for i, cand_i in enumerate(candidates_with_emb):
            if i in used:
                continue
            
            # Start new cluster with this candidate
            cluster = [cand_i]
            cluster_indices = {i}
            
            vec_i = cand_i.features['embedding']
            
            # Find similar candidates
            for j, cand_j in enumerate(candidates_with_emb):
                if j <= i or j in used:
                    continue
                
                vec_j = cand_j.features['embedding']
                similarity = embedding_model.cosine_similarity(vec_i, vec_j)
                
                if similarity >= threshold:
                    cluster.append(cand_j)
                    cluster_indices.add(j)
            
            # Mark as used
            used.update(cluster_indices)
            
            # Merge cluster
            if len(cluster) == 1:
                merged.append(cand_i)
            else:
                merged_cand = self._merge_cluster(cluster)
                merged.append(merged_cand)
        
        # Add candidates without embeddings
        merged.extend(candidates_without_emb)
        
        return merged
    
    def _merge_cluster(self, cluster: List[Candidate]) -> Candidate:
        """
        Merge a cluster of similar candidates
        Keep the highest scored one as representative
        """
        # Sort by score
        sorted_cluster = sorted(cluster, key=lambda c: c.score, reverse=True)
        best = sorted_cluster[0]
        
        # Merge origins
        all_origins = set()
        for cand in cluster:
            all_origins.update(cand.origin)
        best.origin = all_origins
        
        # Store alternative forms
        # if len(cluster) > 1:
        #     alternatives = [c.normalized_surface for c in sorted_cluster[1:]]
        #     best.features['alternatives'] = alternatives
        
        # Average features
        avg_tf = sum(c.features.get('tf', 0) for c in cluster) / len(cluster)
        best.features['tf'] = avg_tf
        
        return best
    
    def process(self, candidates: List[Candidate], 
                embedding_model=None) -> List[Candidate]:
        """
        Apply full post-processing pipeline
        
        Args:
            candidates: Input candidates
            embedding_model: Optional embedding model for semantic merging
        """
   
        # Filter by score threshold
        filtered = filter_by_score(candidates, self.config.score_threshold)
                
        # Filter by stopword ratio
        filtered = filter_by_stopword_ratio(filtered, self.config.stopword_ratio_threshold)
        
        # Group by lemmas and merge
        groups = group_by_lemma_key(filtered)
        merged = [merge_group(group) for group in groups.values()]
        
        # Semantic merging (if enabled and embeddings available)
        if self.config.use_semantic_merging and embedding_model:
            merged = self.semantic_merge(
                merged, 
                embedding_model, 
                threshold=self.config.semantic_merge_threshold
            )

        # Sort by score
        merged.sort(key=lambda c: c.score, reverse=True)
        
        # Apply top-k limit if specified
        if self.config.top_k:
            merged = merged[:self.config.top_k]
        
        logger.info(f"Post-process filters applied (score >= {self.config.score_threshold}, "
                    f"stopword ratio <= {self.config.stopword_ratio_threshold})")
        return merged