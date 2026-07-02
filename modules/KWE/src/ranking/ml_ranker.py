"""
Machine Learning-based ranking using LightGBM

Опциональный компонент (канон Главы 4 — rule-based ранжер): lightgbm/joblib
импортируются лениво, при их отсутствии сервис работает, а ранжер деградирует
в is_available() == False с понятным сообщением в логе.
"""
import numpy as np
from typing import List, Optional, Dict, Tuple
from pathlib import Path
import logging

from ..kwe_types import Candidate

from ..utils.logging import get_logger
logger = get_logger(__name__)


class MLRanker:
    """
    ML-based ranking using gradient boosting (LightGBM)
    """
    
    # Feature names used for training
    FEATURE_NAMES = [
        'tf', 'tf_norm', 'idf', 'tfidf',
        'c_value', 'textrank', 'position', 'pos_pattern',
        'length', 'stopword_ratio',
        'has_proper_noun', 'has_abbr', 'has_hyphen',
        'origin_single', 'origin_dep', 'origin_chunk', 'origin_ngram'
    ]
    
    def __init__(self, model_path: Optional[str] = None):
        """
        Args:
            model_path: Path to trained LightGBM model
        """
        self.model_path = model_path
        self.model = None
        self._initialized = False
    
    def _lazy_init(self):
        """Lazy load model"""
        if self._initialized:
            return

        self.model = None
        if self.model_path and Path(self.model_path).exists():
            try:
                import joblib
            except ImportError:
                logger.error("Пакет joblib не установлен — ML-ранжер недоступен, "
                             "используется rule-based ранжер")
            else:
                logger.info(f"Loading ML ranker from {self.model_path}")
                self.model = joblib.load(self.model_path)
                logger.info("ML ranker loaded")
        else:
            logger.warning(f"ML model not found at {self.model_path} — "
                           "ML ranking will not be available")

        self._initialized = True
    
    def extract_features(self, candidate: Candidate) -> np.ndarray:
        """
        Extract feature vector for a candidate
        
        Args:
            candidate: Candidate to extract features from
            
        Returns:
            Feature vector (numpy array)
        """
        features = []
        
        # Statistical features
        features.append(candidate.features.get('tf', 0.0))
        features.append(candidate.features.get('tf_norm', 0.0))
        features.append(candidate.features.get('idf', 1.0))
        features.append(candidate.features.get('tfidf', 0.0))
        
        # Advanced features
        features.append(candidate.features.get('c_value', 0.0))
        features.append(candidate.features.get('textrank', 0.0))
        features.append(candidate.features.get('position', 0.5))
        features.append(candidate.features.get('pos_pattern', 0.5))
        
        # Structural features
        features.append(float(candidate.length))
        
        # Stopword ratio
        stopword_count = sum(1 for t in candidate.tokens if t.is_stopword)
        stopword_ratio = stopword_count / candidate.length if candidate.length > 0 else 0
        features.append(stopword_ratio)
        
        # Binary features
        has_proper = any(t.pos == 'PROPN' for t in candidate.tokens)
        has_abbr = any(t.is_abbr for t in candidate.tokens)
        has_hyphen = any(t.contains_hyphen for t in candidate.tokens)
        features.append(float(has_proper))
        features.append(float(has_abbr))
        features.append(float(has_hyphen))
        
        # Origin features (one-hot)
        features.append(float('single' in candidate.origin))
        features.append(float('dep' in candidate.origin))
        features.append(float('chunk' in candidate.origin))
        features.append(float('ngram' in candidate.origin))
        
        return np.array(features)
    
    def extract_features_batch(self, candidates: List[Candidate]) -> np.ndarray:
        """
        Extract features for multiple candidates
        
        Args:
            candidates: List of candidates
            
        Returns:
            Feature matrix (n_samples, n_features)
        """
        features_list = [self.extract_features(c) for c in candidates]
        return np.vstack(features_list)
    
    def predict(self, candidates: List[Candidate]) -> np.ndarray:
        """
        Predict scores for candidates using ML model
        
        Args:
            candidates: List of candidates
            
        Returns:
            Array of predicted scores
        """
        self._lazy_init()
        
        if self.model is None:
            logger.warning("ML model not available, returning zeros")
            return np.zeros(len(candidates))
        
        if not candidates:
            return np.array([])
        
        # Extract features
        X = self.extract_features_batch(candidates)
        
        # Predict
        try:
            scores = self.model.predict(X)
            return scores
        except Exception as e:
            logger.error(f"Error during prediction: {e}")
            return np.zeros(len(candidates))
    
    def rank_candidates(self, candidates: List[Candidate]) -> List[Candidate]:
        """
        Rank candidates using ML model
        Updates candidate.score
        
        Args:
            candidates: List of candidates
            
        Returns:
            Sorted candidates by score (descending)
        """
        if not candidates:
            return candidates
        
        # Predict scores
        scores = self.predict(candidates)
        
        # Clip to [0, 1]
        scores = np.clip(scores, 0, 1)
        
        # Assign scores
        for cand, score in zip(candidates, scores):
            cand.score = float(score)
        
        # Sort by score
        return sorted(candidates, key=lambda c: c.score, reverse=True)
    
    def is_available(self) -> bool:
        """Check if ML model is available"""
        self._lazy_init()
        return self.model is not None


def train_ml_ranker(train_data: List[Tuple[Candidate, float]],
                   output_path: str,
                   params: Optional[Dict] = None) -> MLRanker:
    """
    Train ML ranker on labeled data
    
    Args:
        train_data: List of (candidate, label) tuples
                   label: 1.0 for positive (keyword), 0.0 for negative
        output_path: Path to save trained model
        params: Optional LightGBM parameters
        
    Returns:
        Trained MLRanker instance
    """
    try:
        import joblib
        import lightgbm as lgb
    except ImportError as e:
        raise RuntimeError(
            "Для обучения ML-ранжера нужны пакеты lightgbm и joblib "
            f"(pip install lightgbm joblib): {e}"
        ) from e

    if not train_data:
        raise ValueError("Training data is empty")

    # Extract features and labels
    ranker = MLRanker()
    X = ranker.extract_features_batch([item[0] for item in train_data])
    y = np.array([item[1] for item in train_data])
    
    logger.info(f"Training ML ranker on {len(train_data)} samples...")
    logger.info(f"Positive samples: {int(y.sum())}, Negative: {int(len(y) - y.sum())}")
    
    # Default parameters
    default_params = {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.9,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'verbose': -1,
        'seed': 42
    }
    
    if params:
        default_params.update(params)
    
    # Create dataset
    train_dataset = lgb.Dataset(
        X, 
        label=y,
        feature_name=ranker.FEATURE_NAMES,
        free_raw_data=False
    )
    
    # Train model
    model = lgb.train(
        default_params,
        train_dataset,
        num_boost_round=100,
        valid_sets=[train_dataset],
        valid_names=['train']
    )
    
    # Save model
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
    logger.info(f"✓ Model saved to {output_path}")
    
    # Return ranker with loaded model
    ranker.model_path = output_path
    ranker.model = model
    ranker._initialized = True
    
    return ranker


def create_training_data_from_annotations(documents: List,
                                          gold_keywords: List[List[str]],
                                          service) -> List[Tuple[Candidate, float]]:
    """
    Create training data from annotated documents
    
    Args:
        documents: List of Document objects
        gold_keywords: List of lists of gold keywords (lemmatized)
        service: KeywordExtractionService for candidate generation
        
    Returns:
        List of (candidate, label) tuples
    """
    from ..kwe_types import Document
    
    training_data = []
    
    logger.info(f"Creating training data from {len(documents)} documents...")
    total_docs = len(documents)

    for i, (doc, gold_kws) in enumerate(zip(documents, gold_keywords)):
        if (i + 1) % 10 == 0 or i == 0:
            logger.info(f"Processing document {i + 1}/{total_docs} ({100*(i+1)/total_docs:.1f}%)")
        if isinstance(doc, str):
            doc = Document(doc_id=f"doc_{i}", text=doc)
        
        # Extract candidates (without final ranking)
        normalized_text, sentences = service.tokenizer.process_document(doc.text)
        sentences_tokens = service.tokenizer.tokenize_sentences(sentences)
        analyzed_sentences = service.morph.analyze_sentences(sentences_tokens)
        
        if service.parser:
            analyzed_sentences = service.parser.parse_sentences(analyzed_sentences)
        
        sentence_chunks = None
        if service.chunker:
            sentence_chunks = service.chunker.extract_from_sentences(analyzed_sentences, True)
        
        candidates = service.generator.generate_from_document(analyzed_sentences, sentence_chunks)
        candidates = service.generator.deduplicate_candidates(candidates)
        
        # Compute features
        service.feature_computer.initialize_from_document(analyzed_sentences)
        service.feature_computer.compute_all_features(candidates, len(doc.text))
        service.feature_computer.compute_c_value(candidates)
        
        if service.textrank:
            service.textrank.extract_keywords(analyzed_sentences, candidates)
        
        # Normalize gold keywords
        gold_set = set()
        for kw in gold_kws:
            # Normalize: lowercase, split by spaces
            normalized = ' '.join(kw.lower().split())
            gold_set.add(normalized)
        
        # Label candidates
        for cand in candidates:
            lemma_key = ' '.join(cand.canonical_lemmas)
            label = 1.0 if lemma_key in gold_set else 0.0
            training_data.append((cand, label))
        
        if (i + 1) % 10 == 0:
            logger.info(f"Processed {i + 1}/{len(documents)} documents")
    
    pos_count = sum(1 for _, label in training_data if label == 1.0)
    logger.info(f"✓ Created {len(training_data)} training samples ({pos_count} positive)")
    
    return training_data