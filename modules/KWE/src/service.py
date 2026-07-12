"""
Main keyword extraction service
"""
import time
from typing import Optional, Dict
from .kwe_types import Document, ExtractionOutput
from .config import ExtractionConfig
from .preprocess.tokenizer import Tokenizer
from .linguistics.morph import MorphAnalyzer
from .linguistics.parser import DependencyParser
from .linguistics.chunker import NPChunker
from .linguistics.phrase_normalizer import PhraseNormalizer
from .candidates.generator import CandidateGenerator
from .candidates.validator import CandidateValidator
from .features.stats import FeatureComputer
from .features.textrank import TextRank
from .features.embeddings import EmbeddingModel
from .features.corpus_stats import CorpusStatistics
from .ranking.rule_based import RuleBasedRanker
from .ranking.ml_ranker import MLRanker
from .postproc.filter import PostProcessor
from .outputs.json_exporter import build_output

from .utils.logging import get_logger
logger = get_logger(__name__)


class KeywordExtractionService:
    """
    Main service coordinating the extraction pipeline
    """
    
    def __init__(self, config: ExtractionConfig):
        self.config = config
        
        # Initialize components
        self.tokenizer = Tokenizer()
        self.morph = MorphAnalyzer(stopwords=set(config.stopwords))

        # Advanced components (lazy initialization)
        self.parser = None
        self.chunker = None
        self.textrank = None
        self.embedding_model = None
        self.corpus_stats = None
        self.ml_ranker = None

        # Phase 2 components
        if config.use_dependency_parsing:
            self.parser = DependencyParser(model_dir='./MODELS/stanza')
            logger.info("Dependency Parser is loaded.")
        else:
            logger.info("Dependency Parser is disabled.")

        if config.use_np_chunking:
            self.chunker = NPChunker(max_depth=config.dep_max_depth)
            logger.info("NP chunker is loaded.")
        else:
            logger.info("NP chunker is disabled.")

        if config.use_textrank:
            self.textrank = TextRank(
                window_size=config.textrank_window_size,
                damping=config.textrank_damping
            )
            logger.info("Custom TextRank is loaded.")
        else:
            logger.info("Custom TextRank is disabled.")

        # Опциональные компоненты (Phase 3): семантическое слияние — бэкенд
        # по конфигу (fasttext | transformers); загрузка ленивая, при
        # недоступности зависимостей — деградация без падения сервиса.
        if config.use_semantic_merging:
            self.embedding_model = EmbeddingModel.from_config(config)
            logger.info(f"Semantic merging enabled (backend: {config.embedding_backend}).")
        else:
            logger.info("Semantic merging is disabled.")

        if config.corpus_stats_path:
            self.corpus_stats = CorpusStatistics.load(config.corpus_stats_path)
            logger.info("Corpus IDF is loaded.")
        else:
            logger.info("Corpus IDF is disabled.")

        if config.use_ml_ranker and config.ml_model_path:
            self.ml_ranker = MLRanker(model_path=config.ml_model_path)
            logger.info("ML ranker is loaded.")
        else:
            logger.info("ML ranker is disabled (rule-based ranking is used).")

        self.generator = CandidateGenerator(config)
        self.validator = None
        if config.use_candidate_validation:
            self.validator = CandidateValidator(
                min_token_length=config.validator_min_token_length,
                max_consecutive_stopwords=config.validator_max_consecutive_stopwords,
                allow_single_adj=config.validator_allow_single_adj
            )
            logger.info("Candidate validator is loaded.")
        else:
            logger.info("Candidate validator is disabled.")
        self.feature_computer = FeatureComputer()
        self.ranker = RuleBasedRanker(config.weights)
        self.postprocessor = PostProcessor(config)

        # Нормализаторы именных групп по политике числа (ленивый кэш —
        # pymorphy инициализируется один раз на политику)
        self._normalizers = {}

    def _get_normalizer(self, number_policy: str) -> PhraseNormalizer:
        if number_policy not in self._normalizers:
            self._normalizers[number_policy] = PhraseNormalizer(number_policy)
        return self._normalizers[number_policy]
    
    def extract(self, document: Document, 
                config_overrides: Optional[Dict] = None) -> ExtractionOutput:
        """
        Extract keywords from document
        
        Args:
            document: Input document
            config_overrides: Optional config parameter overrides
            
        Returns:
            ExtractionOutput with keywords and metadata
        """
        start_time = time.time()
        
        # Apply config overrides if provided
        config = self.config
        if config_overrides:
            config_dict = config.model_dump()
            config_dict.update(config_overrides)
            config = ExtractionConfig(**config_dict)
            # Reinitialize components with new config
            self.generator = CandidateGenerator(config)
            self.postprocessor = PostProcessor(config)
        
        logger.info("=== Starting KWE process ===")
        
        # Step 1: Preprocess - tokenization and sentence splitting
        normalized_text, sentences = self.tokenizer.process_document(document.text)
        sentences_tokens = self.tokenizer.tokenize_sentences(sentences)
        logger.info("Step 1: Preprocess")
        
        # Step 2: Morphological analysis
        analyzed_sentences = self.morph.analyze_sentences(sentences_tokens)
        logger.info("Step 2: Morphological analysis")

        # Step 3: Dependency parsing (optional)
        if self.parser and config.use_dependency_parsing:
            analyzed_sentences = self.parser.parse_sentences(analyzed_sentences)
            logger.info("Step 3: Dependency parsing")
        else:
            logger.info("Step 3: [Skipped] Dependency parsing")

        # Step 4: NP chunking (optional)
        sentence_chunks = None
        if self.chunker and config.use_np_chunking:
            sentence_chunks = self.chunker.extract_from_sentences(
                analyzed_sentences, 
                use_dependencies=config.use_dependency_parsing
            )
            logger.info("Step 4: NP chunking")
        else:
            logger.info("Step 4: [Skipped] NP chunking")
        
        # Step 5: Generate candidates
        candidates = self.generator.generate_from_document(analyzed_sentences, sentence_chunks)
        candidates = self.generator.deduplicate_candidates(candidates)
        logger.info("Step 5: Generate candidates")

        # Step 5b: Validate candidates (filter by linguistic rules)
        if self.validator and config.use_candidate_validation:
            candidates = self.validator.filter_candidates(candidates)
            logger.info("Step 5b: Candidate validation applied")
        else:
            logger.info("Step 5b: [Skipped] Candidate validation")

        # Step 6: Compute features
        self.feature_computer.initialize_from_document(analyzed_sentences)
        logger.info("Step 6: Compute features")
        
        # Use corpus stats if available
        corpus_idf_dict = None
        if self.corpus_stats:
            corpus_idf_dict = {}
            for cand in candidates:
                idf = self.corpus_stats.get_idf_for_candidate(cand)
                corpus_idf_dict[cand.lemma_key] = idf
            logger.info("Corpus IDF is applied to candidates.")
        
        self.feature_computer.compute_all_features(
            candidates, 
            len(document.text),
            corpus_stats=corpus_idf_dict
        )
        logger.info("Step 6a: Features calculated.")
        
        # Step 6b: Compute C-value (optional)
        if config.use_c_value:
            self.feature_computer.compute_c_value(candidates)
            logger.info("Step 6b: C-Value calculated.")
        
        # Step 6c: Compute TextRank (optional)
        if self.textrank and config.use_textrank:
            self.textrank.extract_keywords(analyzed_sentences, candidates)
            logger.info("Step 6c: TextRank calculated.")
        
        # Step 6d: Compute embeddings (optional)
        if self.embedding_model and config.use_semantic_merging:
            self.embedding_model.compute_embeddings_for_candidates(candidates)
            logger.info("Step 6d: Semantic merging calculated.")
        
        # Step 7: Rank candidates
        if self.ml_ranker and config.use_ml_ranker and self.ml_ranker.is_available():
            # Use ML ranker
            ranked_candidates = self.ml_ranker.rank_candidates(candidates)
            logger.info("Step 7: ML ranker applied.")
        else:
            # Use rule-based ranker
            ranked_candidates = self.ranker.rank_candidates(candidates)
            logger.info("Step 7: Rule-based ranker applied.")
        
        # Step 8: Post-process (filter, deduplicate, semantic merge, limit)
        final_candidates = self.postprocessor.process(
            ranked_candidates,
            embedding_model=self.embedding_model if config.use_semantic_merging else None
        )
        logger.info("Step 8: Post-process.")

        # Step 8b: Нормализация именной группы к согласованному им. падежу
        # (главное слово → начальная форма, определения согласуются) —
        # кладётся в normalized_surface. Нужны deprel из дерева зависимостей.
        if config.normalize_phrases and config.use_dependency_parsing:
            normalizer = self._get_normalizer(config.normalize_number)
            for cand in final_candidates:
                normalized = normalizer.normalize(cand.tokens)
                if normalized:
                    cand.normalized_surface = normalized
            logger.info("Step 8b: Phrase normalization applied.")

        # Step 9: Build output
        processing_time = time.time() - start_time
        
        # Collect models info
        models_info = {
            'morph': 'pymorphy3-2.0.2',
            'tokenizer': 'razdel-0.5.0'
        }
        
        if self.parser and config.use_dependency_parsing:
            models_info['parser'] = 'stanza-ru'
        if self.textrank and config.use_textrank:
            models_info['textrank'] = 'networkx-pagerank'
        if self.embedding_model and self.embedding_model.is_available():
            models_info['embeddings'] = 'fasttext-ru-300'
        if self.corpus_stats:
            models_info['corpus_stats'] = f'{self.corpus_stats.doc_count} docs'
        if self.ml_ranker and self.ml_ranker.is_available():
            models_info['ranker'] = 'lightgbm-ml'
        else:
            models_info['ranker'] = 'rule-based'
        
        output = build_output(document.doc_id, final_candidates, processing_time, models_info)

        logger.info(f"Service is complete. Total candidates - {len(final_candidates)}")
        return output