"""
Dependency parsing using Stanza
"""
import stanza
from typing import List, Dict, Optional
from ..kwe_types import Token

import logging
from ..utils.logging import get_logger
logger = get_logger(__name__)
# ==========================================
# Убраны все предупреждения от модуля Stanza
import warnings
warnings.filterwarnings("ignore", 
    category=FutureWarning,
    module="stanza")
# ==========================================

class DependencyParser:
    """
    Dependency parser wrapper for Stanza
    """
    
    def __init__(self, model_dir: Optional[str] = None, lang: str = 'ru'):
        """
        Initialize parser
        
        Args:
            model_dir: Directory with models (for offline mode)
            lang: Language code
        """
        self.lang = lang
        self.model_dir = model_dir
        self.pipeline = None
        self._initialized = False
    
    def _lazy_init(self):
        """Lazy initialization of Stanza pipeline"""
        if self._initialized:
            return
        
        # Download models if needed (first run)
        # For offline mode, pre-download: stanza.download('ru', model_dir='./models')
        import torch
        use_gpu = torch.cuda.is_available()

        kwargs = {
            'lang': self.lang,
            'processors': 'tokenize,pos,lemma,depparse',
            'tokenize_pretokenized': True,  # Use our tokens
            'logging_level': 'ERROR',
            'use_gpu': use_gpu,  # Use GPU if available
        }

        if self.model_dir:
            # Оффлайн: модели уже лежат в model_dir, в сеть за resources.json
            # не ходим (иначе падение без сети или без прав на запись в model_dir)
            kwargs['dir'] = self.model_dir
            kwargs['download_method'] = None

        self.pipeline = stanza.Pipeline(**kwargs)
        logger.info(f"Stanza initialized (GPU: {use_gpu})")
        self._initialized = True
    
    def parse_sentence(self, tokens: List[Token]) -> List[Token]:
        """
        Parse sentence and add dependency information to tokens
        
        Args:
            tokens: List of Token objects (from morphological analysis)
            
        Returns:
            Updated tokens with head and dep_rel filled
        """
        self._lazy_init()
        
        if not tokens:
            return tokens

        # Prepare input for Stanza (pretokenized)
        # Format: list of sentences, each sentence is list of token strings
        text_tokens = [[t.text for t in tokens]]

        # Parse with pretokenized input
        doc = self.pipeline(text_tokens)
        
        # Extract dependency information
        if doc.sentences:
            sent = doc.sentences[0]
            for i, word in enumerate(sent.words):
                if i < len(tokens):
                    # Head index (0-based, -1 for root)
                    # Stanza uses 1-based indexing, 0 means root
                    head_idx = word.head - 1 if word.head > 0 else -1
                    tokens[i].head = head_idx
                    tokens[i].dep_rel = word.deprel
        
        return tokens
    
    def parse_sentences(self, sentences: List[List[Token]]) -> List[List[Token]]:
        """
        Parse multiple sentences in batch (much faster than one-by-one)

        Args:
            sentences: List of token lists

        Returns:
            Updated sentences with dependency info
        """
        self._lazy_init()

        if not sentences:
            return sentences

        # Filter non-empty sentences and track indices
        non_empty_indices = []
        batch_input = []
        for i, sent_tokens in enumerate(sentences):
            if sent_tokens:
                non_empty_indices.append(i)
                batch_input.append([t.text for t in sent_tokens])

        if not batch_input:
            return sentences

        # Parse all sentences in one batch call
        doc = self.pipeline(batch_input)

        # Map results back to original sentences
        for batch_idx, orig_idx in enumerate(non_empty_indices):
            if batch_idx < len(doc.sentences):
                stanza_sent = doc.sentences[batch_idx]
                orig_tokens = sentences[orig_idx]

                for i, word in enumerate(stanza_sent.words):
                    if i < len(orig_tokens):
                        head_idx = word.head - 1 if word.head > 0 else -1
                        orig_tokens[i].head = head_idx
                        orig_tokens[i].dep_rel = word.deprel

        return sentences


def find_head_in_phrase(tokens: List[Token]) -> int:
    """
    Find the syntactic head of a phrase
    
    Args:
        tokens: List of tokens in phrase
        
    Returns:
        Index of head token in the list
    """
    if not tokens:
        return 0
    
    # If only one token, it's the head
    if len(tokens) == 1:
        return 0
    
    # Find token whose head is outside the phrase or is root
    token_ids = {t.token_id for t in tokens}
    
    for i, token in enumerate(tokens):
        if token.head == -1:  # Root
            return i
        # Check if head is outside phrase
        head_token = next((t for t in tokens if t.token_id == token.head), None)
        if head_token is None:
            return i
    
    # Fallback: find rightmost NOUN/PROPN
    for i in range(len(tokens) - 1, -1, -1):
        if tokens[i].pos in ['NOUN', 'PROPN']:
            return i
    
    # Final fallback: last token
    return len(tokens) - 1