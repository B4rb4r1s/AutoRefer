"""
Script to train ML ranker on annotated data
Requires: documents + gold keywords (manual annotations)
"""
import sys
from pathlib import Path
import argparse
import json
import logging

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src import KeywordExtractionService, Document, ExtractionConfig
from src.ranking.ml_ranker import train_ml_ranker, create_training_data_from_annotations

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_annotations(annotation_file: str) -> tuple:
    """
    Load annotated data from JSON file
    
    Expected format:
    [
        {
            "doc_id": "doc1",
            "text": "Document text...",
            "keywords": ["keyword1", "keyword2", ...]
        },
        ...
    ]
    
    Args:
        annotation_file: Path to JSON file with annotations
        
    Returns:
        Tuple of (documents, gold_keywords)
    """
    with open(annotation_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    documents = []
    gold_keywords = []
    
    for item in data:
        # Skip items without keywords or text
        if 'keywords' not in item or not item.get('text'):
            continue

        doc = Document(
            doc_id=item.get('doc_id', f"doc_{len(documents)}"),
            text=item['text']
        )
        documents.append(doc)

        # Normalize keywords to lemmatized form
        # Support both formats: list of strings or list of dicts with 'surface_form'
        raw_keywords = item['keywords']
        keywords = []
        for kw in raw_keywords:
            if isinstance(kw, dict):
                # Dict format: {'surface_form': 'keyword', ...}
                kw_str = kw.get('surface_form', kw.get('keyword', ''))
            else:
                # String format
                kw_str = str(kw)
            if kw_str:
                keywords.append(kw_str.lower().strip())
        gold_keywords.append(keywords)
    
    logger.info(f"Loaded {len(documents)} annotated documents")
    
    return documents, gold_keywords


def train_ranker(annotation_file: str,
                output_model_path: str,
                config: ExtractionConfig = None) -> None:
    """
    Train ML ranker on annotated data
    
    Args:
        annotation_file: Path to annotations JSON
        output_model_path: Path to save trained model
        config: Optional extraction config
    """
    # Load annotations
    logger.info(f"Loading annotations from {annotation_file}")
    documents, gold_keywords = load_annotations(annotation_file)
    
    # Initialize service
    if config is None:
        config = ExtractionConfig(
            use_dependency_parsing=True,
            use_np_chunking=False,
            use_textrank=True,
            use_c_value=True,
            use_ml_ranker=False  # Don't use ML for training data generation
        )
    
    logger.info("Initializing extraction service...")
    service = KeywordExtractionService(config)
    
    # Create training data
    logger.info("Generating training data from annotations...")
    training_data = create_training_data_from_annotations(
        documents,
        gold_keywords,
        service
    )
    
    if not training_data:
        logger.error("No training data generated!")
        return
    
    # Train model
    logger.info(f"Training ML ranker...")
    ranker = train_ml_ranker(
        training_data,
        output_model_path,
        params={
            'num_leaves': 31,
            'learning_rate': 0.05,
            'n_estimators': 100
        }
    )
    
    logger.info(f"\n✓ ML ranker trained and saved to {output_model_path}")
    logger.info("\nTo use this model:")
    logger.info(f"  config.use_ml_ranker = True")
    logger.info(f"  config.ml_model_path = '{output_model_path}'")


def create_example_annotations(output_file: str):
    """
    Create example annotations file
    
    Args:
        output_file: Path to save example
    """
    example = [
        {
            "doc_id": "example_001",
            "text": """
            Универсальная десятичная классификация (УДК) является международной
            системой классификации документов. УДК широко используется в библиотеках
            для организации систематических каталогов научной литературы.
            """,
            "keywords": [
                "универсальная десятичная классификация",
                "удк",
                "система классификации",
                "библиотеки",
                "систематический каталог",
                "научная литература"
            ]
        },
        {
            "doc_id": "example_002",
            "text": """
            Машинное обучение представляет собой раздел искусственного интеллекта,
            изучающий методы построения алгоритмов, способных обучаться.
            Глубокое обучение является подразделом машинного обучения.
            """,
            "keywords": [
                "машинное обучение",
                "искусственный интеллект",
                "алгоритм",
                "глубокое обучение"
            ]
        }
    ]
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(example, f, ensure_ascii=False, indent=2)
    
    logger.info(f"✓ Example annotations saved to {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Train ML ranker on annotated data"
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train ML ranker')
    train_parser.add_argument(
        '--annotations',
        required=True,
        help='Path to annotations JSON file'
    )
    train_parser.add_argument(
        '--output',
        required=True,
        help='Path to save trained model'
    )
    
    # Example command
    example_parser = subparsers.add_parser(
        'create-example',
        help='Create example annotations file'
    )
    example_parser.add_argument(
        '--output',
        default='annotations_example.json',
        help='Output file path'
    )
    
    args = parser.parse_args()
    
    if args.command == 'train':
        train_ranker(args.annotations, args.output)
    elif args.command == 'create-example':
        create_example_annotations(args.output)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()