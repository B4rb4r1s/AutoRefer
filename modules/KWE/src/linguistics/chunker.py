"""
Noun Phrase (NP) chunking
"""
from typing import List, Set
from dataclasses import dataclass
from ..kwe_types import Token

import logging
from ..utils.logging import get_logger
logger = get_logger(__name__)


@dataclass
class NPChunk:
    """Noun phrase chunk"""
    tokens: List[Token]
    start_idx: int
    end_idx: int
    
    @property
    def length(self) -> int:
        return len(self.tokens)


# Dependency relations that indicate NP components
NP_DEPENDENCY_RELS = {
    'amod',      # adjectival modifier
    'nmod',      # nominal modifier
    'compound',  # compound
    'nummod',    # numeric modifier
    'det',       # determiner
    'case',      # case marking (prepositions)
    'flat',      # flat multiword expression
    'fixed',     # fixed multiword expression
    'appos',     # appositional modifier
    'acl',       # clausal modifier of noun
}


class NPChunker:
    """
    Extract noun phrases using dependency information
    """
    
    def __init__(self, max_depth: int = 2):
        """
        Args:
            max_depth: Maximum depth to traverse dependencies
        """
        self.max_depth = max_depth
    
    def extract_np_from_head(self, head_token: Token, all_tokens: List[Token]) -> NPChunk:
        """
        Extract NP with given noun as head using dependency tree
        
        Args:
            head_token: Head noun token
            all_tokens: All tokens in sentence
            
        Returns:
            NPChunk containing the noun phrase
        """
        # Collect all dependents recursively
        np_token_ids = {head_token.token_id}
        
        def collect_dependents(token_id: int, depth: int):
            if depth >= self.max_depth:
                return
            
            for token in all_tokens:
                if token.head == token_id and token.dep_rel in NP_DEPENDENCY_RELS:
                    np_token_ids.add(token.token_id)
                    collect_dependents(token.token_id, depth + 1)
        
        collect_dependents(head_token.token_id, 0)

        # Collect tokens and sort by position
        np_tokens = [t for t in all_tokens if t.token_id in np_token_ids]
        np_tokens.sort(key=lambda t: t.token_id)

        if np_tokens:
            return NPChunk(
                tokens=np_tokens,
                start_idx=np_tokens[0].token_id,
                end_idx=np_tokens[-1].token_id
            )

        return NPChunk(tokens=[head_token], start_idx=head_token.token_id, end_idx=head_token.token_id)
    
    def extract_np_pattern_based(self, tokens: List[Token]) -> List[NPChunk]:
        """
        Extract NPs using simple POS patterns (fallback)
        Pattern: (DET)? (NUM)? (ADJ)* (NOUN|PROPN)+
        
        Args:
            tokens: List of tokens
            
        Returns:
            List of NP chunks
        """
        chunks = []
        i = 0
        
        while i < len(tokens):
            # Start of potential NP
            start = i
            np_tokens = []
            
            # Optional determiner
            if i < len(tokens) and tokens[i].pos == 'DET':
                np_tokens.append(tokens[i])
                i += 1
            
            # Optional numeral
            if i < len(tokens) and tokens[i].pos == 'NUM':
                np_tokens.append(tokens[i])
                i += 1
            
            # Zero or more adjectives
            while i < len(tokens) and tokens[i].pos == 'ADJ':
                np_tokens.append(tokens[i])
                i += 1
            
            # One or more nouns/proper nouns
            noun_count = 0
            while i < len(tokens) and tokens[i].pos in ['NOUN', 'PROPN']:
                np_tokens.append(tokens[i])
                noun_count += 1
                i += 1
            
            # If we found at least one noun, create chunk
            if noun_count > 0 and len(np_tokens) > 1:  # At least 2 tokens for phrase
                chunks.append(NPChunk(
                    tokens=np_tokens,
                    start_idx=start,
                    end_idx=i - 1
                ))
            elif noun_count == 0 and np_tokens:
                # Reset if no noun found
                i = start + 1
            elif noun_count > 0:
                # Single noun, skip
                pass
        
        return chunks
    
    def extract_chunks(self, tokens: List[Token], use_dependencies: bool = True) -> List[NPChunk]:
        """
        Extract all NP chunks from sentence
        
        Args:
            tokens: List of tokens with dependency info
            use_dependencies: Use dependency-based extraction (requires parsed tokens)
            
        Returns:
            List of NP chunks
        """
        chunks = []
        
        if use_dependencies and any(t.head is not None for t in tokens):
            # Dependency-based extraction
            seen_heads = set()

            for token in tokens:
                if token.pos in ['NOUN', 'PROPN'] and token.token_id not in seen_heads:
                    chunk = self.extract_np_from_head(token, tokens)
                    
                    # Only keep chunks with 2+ tokens
                    if chunk.length >= 2:
                        chunks.append(chunk)
                        # Mark all tokens in chunk as seen
                        seen_heads.update(t.token_id for t in chunk.tokens)
        else:
            # Pattern-based fallback
            chunks = self.extract_np_pattern_based(tokens)
        
        return chunks
    
    def extract_from_sentences(self, sentences: List[List[Token]], use_dependencies: bool = True) -> List[List[NPChunk]]:
        """
        Extract NP chunks from multiple sentences
        
        Args:
            sentences: List of token lists
            use_dependencies: Use dependency parsing
            
        Returns:
            List of chunk lists (one per sentence)
        """
        result = []
        for sent in sentences:
            result.append(self.extract_chunks(sent, use_dependencies))

        logger.info(f"NP chunker complete ({len(result)} chunks)")
        return result