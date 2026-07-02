"""
Morphological analysis using pymorphy2
"""
import pymorphy3
from typing import List, Set, Dict
import sys
from pathlib import Path

# Ensure types can be imported
if __name__ != '__main__':
    from ..kwe_types import Token
else:
    # For standalone testing
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    from src.kwe_types import Token


def detect_abbr(text: str) -> bool:
    """
    Detect if token is an abbreviation
    
    Args:
        text: Token text
        
    Returns:
        True if abbreviation
    """
    # All uppercase with 2+ chars
    if len(text) >= 2 and text.isupper():
        return True
    
    # Contains dots (like U.D.K.)
    if '.' in text and len(text.replace('.', '')) >= 2:
        return True
    
    return False


# Mapping pymorphy2 tags to Universal POS tags
PYMORPHY_TO_UPOS = {
    'NOUN': 'NOUN',
    'ADJF': 'ADJ',
    'ADJS': 'ADJ',
    'COMP': 'ADV',
    'VERB': 'VERB',
    'INFN': 'VERB',
    'PRTF': 'VERB',
    'PRTS': 'VERB',
    'GRND': 'VERB',
    'NUMR': 'NUM',
    'ADVB': 'ADV',
    'NPRO': 'PRON',
    'PRED': 'ADV',
    'PREP': 'ADP',
    'CONJ': 'CCONJ',
    'PRCL': 'PART',
    'INTJ': 'INTJ',
}


class MorphAnalyzer:
    """Morphological analyzer wrapper with caching"""

    def __init__(self, stopwords: Set[str] = None, cache_size: int = 10000):
        self.morph = pymorphy3.MorphAnalyzer()
        self.stopwords = stopwords or set()
        self._cache = {}  # Cache: text -> (lemma, pos, is_abbr)
        self._cache_size = cache_size

    def _analyze_word(self, text: str) -> tuple:
        """
        Analyze word and return (lemma, pos, is_abbr) with caching
        """
        # Check cache first
        if text in self._cache:
            return self._cache[text]

        # Check if abbreviation
        is_abbr = detect_abbr(text)

        # Check if punctuation
        if all(not c.isalnum() for c in text):
            lemma, pos = text, 'PUNCT'
        elif is_abbr:
            lemma, pos = text, 'PROPN'
        else:
            parses = self.morph.parse(text)
            if parses:
                best_parse = parses[0]
                lemma = best_parse.normal_form
                pymor_pos = best_parse.tag.POS
                pos = PYMORPHY_TO_UPOS.get(pymor_pos, 'X')
            else:
                lemma, pos = text.lower(), 'X'

        result = (lemma, pos, is_abbr)

        # Add to cache (with size limit)
        if len(self._cache) < self._cache_size:
            self._cache[text] = result

        return result

    def analyze_token(self, token_dict: Dict, token_id: int, sent_id: int) -> Token:
        """
        Analyze single token and return Token object

        Args:
            token_dict: Dict with 'text', 'start_char', 'end_char' from tokenizer
            token_id: Token index in sentence
            sent_id: Sentence ID

        Returns:
            Token object with morphological information
        """
        text = token_dict['text']
        start_char = token_dict['start_char']
        end_char = token_dict['end_char']

        # Use cached analysis
        lemma, pos, is_abbr = self._analyze_word(text)

        # Check if stopword
        is_stopword = lemma.lower() in self.stopwords
        
        return Token(
            text=text,
            lemma=lemma,
            pos=pos,
            start_char=start_char,
            end_char=end_char,
            sent_id=sent_id,
            token_id=token_id,
            is_stopword=is_stopword,
            is_abbr=is_abbr,
            contains_hyphen='-' in text,
            head=None,  # Will be filled by parser
            dep_rel=None  # Will be filled by parser
        )
    
    def analyze_tokens(self, token_dicts: List[Dict], sent_id: int) -> List[Token]:
        """
        Analyze list of token dictionaries
        """
        tokens = []
        for i, tok_dict in enumerate(token_dicts):
            token = self.analyze_token(tok_dict, i, sent_id)
            tokens.append(token)
        return tokens
    
    def analyze_sentences(self, sentences_tokens: List[List[Dict]]) -> List[List[Token]]:
        """
        Analyze all sentences
        """
        analyzed = []
        for sent_tokens in sentences_tokens:
            if sent_tokens:
                sent_id = sent_tokens[0].get('sent_id', 0)
                analyzed.append(self.analyze_tokens(sent_tokens, sent_id))
        return analyzed