"""
Output formatting to JSON
"""
from typing import List, Dict
import numpy as np
from ..kwe_types import Candidate, ExtractionOutput, KeywordOutput


def candidate_to_dict(candidate: Candidate) -> Dict:
    """
    Convert Candidate to dictionary for JSON output
    """
    tokens_data = []
    for token in candidate.tokens:
        tokens_data.append({
            'text': token.text,
            'lemma': token.lemma,
            'pos': token.pos,
            'start': token.start_char,
            'end': token.end_char
        })
    
    # Filter out numpy types from features
    filtered_features = {}
    for k, v in candidate.features.items():
        if isinstance(v, (np.floating, np.integer)):
            filtered_features[k] = float(v)
        elif isinstance(v, np.ndarray):
            continue  # Skip embedding vectors
        elif isinstance(v, float):
            filtered_features[k] = round(v, 4)
        else:
            filtered_features[k] = v
    
    return {
        'surface_form': ' '.join([t.text for t in candidate.tokens]),
        'normalized_surface_form': candidate.normalized_surface,
        'canonical_lemma_form': candidate.canonical_lemmas,
        'tokens': tokens_data,
        'origin': list(candidate.origin),
        # 'alternatives':list(candidate.alternatives),
        'score': round(candidate.score, 4),
        'features': filtered_features
    }


def build_output(doc_id: str, 
                candidates: List[Candidate],
                processing_time: float = 0.0,
                models_info: Dict = None) -> ExtractionOutput:
    """
    Build final extraction output
    
    Args:
        doc_id: Document ID
        candidates: Final candidates
        processing_time: Processing time in seconds
        models_info: Optional dict with model information
    """
    keywords = [KeywordOutput(**candidate_to_dict(c)) for c in candidates]
    
    # Build models info
    used_models = models_info or {
        'morph': 'pymorphy2-0.9',
        'tokenizer': 'razdel-0.5'
    }
    
    processing_meta = {
        'time_seconds': round(processing_time, 3),
        'total_candidates': len(candidates),
        'used_models': used_models
    }
    
    return ExtractionOutput(
        doc_id=doc_id,
        keywords=keywords,
        processing_meta=processing_meta
    )