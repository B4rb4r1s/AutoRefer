"""
Text preprocessing: tokenization and sentence splitting
"""
import re
import unicodedata
from typing import List, Dict
from razdel import tokenize, sentenize


def normalize_unicode(text: str) -> str:
    """
    Normalize unicode, remove control characters, normalize whitespace
    """
    # Normalize to NFC form
    text = unicodedata.normalize('NFC', text)
    
    # Remove control characters except newlines and tabs
    text = ''.join(char for char in text if unicodedata.category(char)[0] != 'C' or char in '\n\t')
    
    # Normalize whitespace
    text = re.sub(r'\r\n', '\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n\n+', '\n\n', text)
    
    return text.strip()


def sentence_split(text: str) -> List[Dict]:
    """
    Split text into sentences using razdel
    Returns list of dicts with 'text', 'start', 'end'
    """
    sentences = []
    for i, sent in enumerate(sentenize(text)):
        sentences.append({
            'text': sent.text,
            'start': sent.start,
            'end': sent.stop,
            'sent_id': i
        })
    return sentences


def simple_tokenize(sentence: str, start_offset: int = 0) -> List[Dict]:
    """
    Tokenize sentence, preserve character positions
    Returns list of dicts with 'text', 'start_char', 'end_char'
    """
    tokens = []
    for tok in tokenize(sentence):
        tokens.append({
            'text': tok.text,
            'start_char': tok.start + start_offset,
            'end_char': tok.stop + start_offset
        })
    return tokens


class Tokenizer:
    """Main tokenizer class"""
    
    def __init__(self):
        pass
    
    def process_document(self, text: str) -> tuple[str, List[Dict]]:
        """
        Process document: normalize and split into sentences
        Returns (normalized_text, sentences)
        """
        normalized = normalize_unicode(text)
        sentences = sentence_split(normalized)
        return normalized, sentences
    
    def tokenize_sentences(self, sentences: List[Dict]) -> List[List[Dict]]:
        """
        Tokenize all sentences
        Returns list of token lists (one per sentence)
        """
        tokenized = []
        for sent in sentences:
            tokens = simple_tokenize(sent['text'], sent['start'])
            # Add sentence id to each token
            for tok in tokens:
                tok['sent_id'] = sent['sent_id']
            tokenized.append(tokens)
        return tokenized