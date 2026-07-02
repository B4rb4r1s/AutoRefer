"""
TextRank algorithm for keyword extraction
"""
import networkx as nx
from typing import List, Dict, Set
from collections import defaultdict
from ..kwe_types import Token, Candidate


class TextRank:
    """
    TextRank algorithm implementation for keyword extraction
    """
    
    def __init__(self, window_size: int = 5, damping: float = 0.85, iterations: int = 30):
        """
        Args:
            window_size: Window size for co-occurrence
            damping: Damping factor for PageRank
            iterations: Number of PageRank iterations
        """
        self.window_size = window_size
        self.damping = damping
        self.iterations = iterations
    
    def build_word_graph(self, sentences: List[List[Token]], pos_filter: Set[str] = None) -> nx.Graph:
        """
        Build word co-occurrence graph
        
        Args:
            sentences: List of token lists
            pos_filter: POS tags to include (default: NOUN, PROPN, ADJ)
            
        Returns:
            NetworkX graph
        """
        if pos_filter is None:
            pos_filter = {'NOUN', 'PROPN', 'ADJ'}
        
        # Create graph
        graph = nx.Graph()
        
        # Process each sentence
        for sent_tokens in sentences:
            # Filter tokens by POS
            filtered = [(i, t) for i, t in enumerate(sent_tokens) 
                       if t.pos in pos_filter and not t.is_stopword]
            
            # Add nodes
            for _, token in filtered:
                node = token.lemma.lower()
                if node not in graph:
                    graph.add_node(node, weight=1.0)
            
            # Add edges based on co-occurrence within window
            # Window is applied to filtered tokens, not original positions
            for i, (_, t1) in enumerate(filtered):
                for j in range(i + 1, min(i + self.window_size + 1, len(filtered))):
                    _, t2 = filtered[j]

                    node1 = t1.lemma.lower()
                    node2 = t2.lemma.lower()

                    if graph.has_edge(node1, node2):
                        graph[node1][node2]['weight'] += 1
                    else:
                        graph.add_edge(node1, node2, weight=1)
        
        return graph
    
    def compute_scores(self, graph: nx.Graph) -> Dict[str, float]:
        """
        Compute TextRank scores using PageRank
        
        Args:
            graph: Word co-occurrence graph
            
        Returns:
            Dict mapping lemma to score
        """
        if len(graph) == 0:
            return {}
        
        # Run PageRank
        try:
            scores = nx.pagerank(
                graph,
                alpha=self.damping,
                max_iter=self.iterations,
                weight='weight'
            )
        except:
            # Fallback to degree centrality if PageRank fails
            scores = nx.degree_centrality(graph)
        
        return scores
    
    def compute_phrase_score(self, candidate: Candidate, word_scores: Dict[str, float]) -> float:
        """
        Compute TextRank score for a phrase candidate

        Args:
            candidate: Candidate phrase
            word_scores: Word-level TextRank scores

        Returns:
            Phrase score (sum of word scores, normalized)
        """
        scores = []

        for token in candidate.tokens:
            # Skip stopwords - they don't contribute to phrase importance
            if token.is_stopword:
                continue
            lemma = token.lemma.lower()
            if lemma in word_scores:
                scores.append(word_scores[lemma])

        if scores:
            # Sum of scores rewards multi-word terms with multiple important words
            # Normalize by sqrt(len) to balance single vs multi-word terms
            return sum(scores) / (len(scores) ** 0.5)

        return 0.0
    
    def extract_keywords(self, sentences: List[List[Token]], 
                        candidates: List[Candidate]) -> None:
        """
        Compute TextRank scores for all candidates
        Updates candidate.features['textrank']
        
        Args:
            sentences: Document sentences
            candidates: List of candidates to score
        """
        # Build graph and compute word scores
        graph = self.build_word_graph(sentences)
        word_scores = self.compute_scores(graph)
        
        # Score each candidate
        for candidate in candidates:
            score = self.compute_phrase_score(candidate, word_scores)
            candidate.features['textrank'] = score
    
    def get_top_words(self, sentences: List[List[Token]], top_k: int = 20) -> List[tuple]:
        """
        Get top K words by TextRank score
        
        Args:
            sentences: Document sentences
            top_k: Number of top words to return
            
        Returns:
            List of (word, score) tuples
        """
        graph = self.build_word_graph(sentences)
        scores = self.compute_scores(graph)
        
        # Sort by score
        sorted_words = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        
        return sorted_words[:top_k]