"""
Script to build corpus statistics from a collection of documents
Run this on your document corpus to improve IDF calculations
"""
import sys
from pathlib import Path
import argparse
import logging

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src import KeywordExtractionService, Document, ExtractionConfig
from src.features.corpus_stats import CorpusStatistics

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_documents_from_directory(directory: str, pattern: str = "*.txt") -> list:
    """
    Load all text files from directory
    
    Args:
        directory: Directory path
        pattern: File pattern to match
        
    Returns:
        List of Document objects
    """
    dir_path = Path(directory)
    
    if not dir_path.exists():
        raise ValueError(f"Directory not found: {directory}")
    
    documents = []
    
    for file_path in dir_path.glob(pattern):
        try:
            text = file_path.read_text(encoding='utf-8')
            doc = Document(doc_id=file_path.stem, text=text)
            documents.append(doc)
        except Exception as e:
            logger.warning(f"Error reading {file_path}: {e}")
    
    logger.info(f"Loaded {len(documents)} documents from {directory}")
    return documents


def build_corpus_stats(documents: list, 
                      output_path: str,
                      config: ExtractionConfig = None) -> CorpusStatistics:
    """
    Build corpus statistics
    
    Args:
        documents: List of Document objects
        output_path: Path to save statistics
        config: Optional extraction config
        
    Returns:
        CorpusStatistics object
    """
    if config is None:
        config = ExtractionConfig(
            use_dependency_parsing=False,  # Faster
            use_np_chunking=False,
            use_textrank=False,
            use_c_value=False
        )
    
    # Initialize service (for tokenization and morphology)
    logger.info("Initializing extraction service...")
    service = KeywordExtractionService(config)
    
    # Build statistics
    logger.info(f"Building corpus statistics from {len(documents)} documents...")
    stats = CorpusStatistics()
    
    for i, doc in enumerate(documents):
        # Tokenize and analyze
        normalized_text, sentences = service.tokenizer.process_document(doc.text)
        sentences_tokens = service.tokenizer.tokenize_sentences(sentences)
        analyzed_sentences = service.morph.analyze_sentences(sentences_tokens)
        
        # Add to statistics
        stats.add_document(analyzed_sentences)
        
        if (i + 1) % 100 == 0:
            logger.info(f"Processed {i + 1}/{len(documents)} documents")
    
    # Save statistics
    logger.info(f"Saving corpus statistics to {output_path}")
    stats.save(output_path)
    
    # Print summary
    summary = stats.get_statistics()
    logger.info("\nCorpus Statistics Summary:")
    logger.info(f"  Documents: {summary['doc_count']}")
    logger.info(f"  Unique terms: {summary['unique_terms']}")
    logger.info(f"  Total terms: {summary['total_terms']}")
    logger.info(f"  Avg doc length: {summary['avg_doc_length']:.1f} tokens")
    logger.info("\nTop 10 terms:")
    for term, freq in summary['top_terms'][:10]:
        logger.info(f"    {term}: {freq}")
    
    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Build corpus statistics for IDF computation"
    )
    parser.add_argument(
        '--input-dir',
        required=True,
        help='Directory with text documents'
    )
    parser.add_argument(
        '--output',
        required=True,
        help='Output file path (.pkl or .json)'
    )
    parser.add_argument(
        '--pattern',
        default='*.txt',
        help='File pattern to match (default: *.txt)'
    )
    parser.add_argument(
        '--limit',
        type=int,
        help='Limit number of documents to process'
    )
    
    args = parser.parse_args()
    
    # Load documents
    documents = load_documents_from_directory(args.input_dir, args.pattern)
    
    if args.limit:
        documents = documents[:args.limit]
        logger.info(f"Limited to {args.limit} documents")
    
    if not documents:
        logger.error("No documents found!")
        return
    
    # Build statistics
    stats = build_corpus_stats(documents, args.output)
    
    logger.info(f"\n✓ Corpus statistics saved to {args.output}")
    logger.info("\nTo use these statistics:")
    logger.info(f"  config.corpus_stats_path = '{args.output}'")
    logger.info("  or")
    logger.info(f"  export CORPUS_STATS_PATH={args.output}")


if __name__ == "__main__":
    main()