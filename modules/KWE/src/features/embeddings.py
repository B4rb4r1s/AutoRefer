"""
Word embeddings for semantic similarity
Supports FastText and Word2Vec
"""
import numpy as np
import fasttext
import fasttext.util
from typing import Optional, List
from pathlib import Path

import logging
logger = logging.getLogger(__name__)

from ..kwe_types import Token, Candidate



class EmbeddingModel:
    """
    Wrapper for word embedding models (FastText, Word2Vec)
    """
    
    def __init__(self, model_path: Optional[str] = None, model_type: str = 'fasttext'):
        """
        Args:
            model_path: Path to pre-trained model
            model_type: 'fasttext' or 'word2vec'
        """
        self.model_path = model_path
        self.model_type = model_type
        self.model = None
        self.vector_size = 300  # Default
        self._initialized = False
    
    def _lazy_init(self):
        """Lazy initialization of embedding model"""
        if self._initialized:
            return
        
        if self.model_path and Path(self.model_path).exists():
            logger.info(f"Loading embeddings from {self.model_path}")
            if self.model_type == 'fasttext':
                self.model = fasttext.load_model(str(self.model_path))
                self.vector_size = self.model.get_dimension()
            else:
                raise ValueError(f"Unsupported model type: {self.model_type}")
        else:
            # Download compact Russian model if not provided
            logger.info("Downloading FastText Russian model (this may take a few minutes)...")
            try:
                fasttext.util.download_model('ru', if_exists='ignore')
                self.model = fasttext.load_model('cc.ru.300.bin')
                self.vector_size = 300
                logger.info("✓ Model loaded successfully")
            except Exception as e:
                logger.warning(f"Could not load FastText model: {e}")
                logger.warning("Embeddings will not be available")
                self.model = None
        
        self._initialized = True
    
    def get_word_vector(self, word: str) -> Optional[np.ndarray]:
        """
        Get vector for a single word
        
        Args:
            word: Word to get vector for
            
        Returns:
            Numpy array of shape (vector_size,) or None
        """
        self._lazy_init()
        
        if self.model is None:
            return None
        
        try:
            if self.model_type == 'fasttext':
                return self.model.get_word_vector(word.lower())
        except Exception as e:
            logger.debug(f"Could not get vector for '{word}': {e}")
            return None
    
    def get_token_vector(self, token: Token) -> Optional[np.ndarray]:
        """
        Get vector for a token (uses lemma preferably)
        
        Args:
            token: Token object
            
        Returns:
            Vector or None
        """
        # Try lemma first, then original text
        vec = self.get_word_vector(token.lemma)
        if vec is None:
            vec = self.get_word_vector(token.text)
        return vec
    
    def get_phrase_vector(self, candidate: Candidate, method: str = 'mean') -> Optional[np.ndarray]:
        """
        Get vector representation for a phrase
        
        Args:
            candidate: Candidate phrase
            method: 'mean', 'sum', or 'weighted_mean'
            
        Returns:
            Averaged vector or None
        """
        vectors = []
        
        for token in candidate.tokens:
            vec = self.get_token_vector(token)
            if vec is not None:
                vectors.append(vec)
        
        if not vectors:
            return None
        
        vectors = np.array(vectors)
        
        if method == 'mean':
            return np.mean(vectors, axis=0)
        elif method == 'sum':
            return np.sum(vectors, axis=0)
        elif method == 'weighted_mean':
            # Weight by inverse position (first words more important)
            weights = 1.0 / (np.arange(len(vectors)) + 1)
            weights = weights / weights.sum()
            return np.average(vectors, axis=0, weights=weights)
        else:
            return np.mean(vectors, axis=0)
    
    def cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Compute cosine similarity between two vectors
        
        Args:
            vec1, vec2: Vectors to compare
            
        Returns:
            Similarity score in [0, 1]
        """
        if vec1 is None or vec2 is None:
            return 0.0
        
        # Normalize
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        similarity = np.dot(vec1, vec2) / (norm1 * norm2)
        
        # Clip to [0, 1] (cosine can be negative, but we want similarity)
        return max(0.0, min(1.0, (similarity + 1) / 2))
    
    def compute_embeddings_for_candidates(self, candidates: List[Candidate]) -> None:
        """
        Compute and store embedding vectors for all candidates
        Updates candidate.features['embedding']
        
        Args:
            candidates: List of candidates
        """
        self._lazy_init()
        
        if self.model is None:
            logger.warning("Embedding model not available, skipping")
            return
        
        for candidate in candidates:
            vec = self.get_phrase_vector(candidate, method='mean')
            if vec is not None:
                candidate.features['embedding'] = vec
    
    def is_available(self) -> bool:
        """Check if embedding model is available"""
        self._lazy_init()
        return self.model is not None


def download_fasttext_model(lang: str = 'ru', output_dir: str = './models') -> str:
    """
    Download FastText model for a language
    
    Args:
        lang: Language code ('ru', 'en', etc.)
        output_dir: Directory to save model
        
    Returns:
        Path to downloaded model
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Downloading FastText model for {lang}...")
    fasttext.util.download_model(lang, if_exists='ignore')
    
    model_file = f'cc.{lang}.300.bin'
    target_path = os.path.join(output_dir, model_file)
    
    # Move to target directory
    if os.path.exists(model_file) and not os.path.exists(target_path):
        import shutil
        shutil.move(model_file, target_path)
    
    print(f"✓ Model saved to {target_path}")
    return target_path