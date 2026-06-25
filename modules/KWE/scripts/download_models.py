"""
Script to download required Stanza models for offline usage
Run this once before deploying to offline environment
"""
import stanza
import fasttext
import fasttext.util

import os


def download_stanza_model(model_dir: str = "./MODELS/stanza-1_11"):
    """
    Download Stanza models for Russian
    
    Args:
        model_dir: Directory to save models
    """
    print(f"Downloading Stanza models to {model_dir}...")
    
    # Create directory if not exists
    os.makedirs(model_dir, exist_ok=True)
    
    # Download Russian models
    # Includes: tokenization, POS tagging, lemmatization, dependency parsing
    stanza.download(
        lang='ru',
        model_dir=model_dir,
        processors='tokenize,pos,lemma,depparse',
        logging_level='INFO'
    )
    
    print(f"\n✓ Models downloaded successfully to {model_dir}")
    print("\nYou can now use the system offline by setting MODEL_DIR environment variable:")
    print(f"  export MODEL_DIR={os.path.abspath(model_dir)}")


def download_stanza(lang: str = 'ru', output_dir: str = './MODELS') -> str:
    print(f"Downloading Stanza model for {lang}...")
    stanza.download(f'{lang}', model_dir=f'{output_dir}/stanza')


def download_fasttext_model(lang: str = 'ru', output_dir: str = './MODELS') -> str:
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


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Download Stanza models")
    parser.add_argument(
        '--model-dir',
        default='./MODELS/stanza-1_11',
        help='Directory to save models (default: ./MODELS/stanza-1_11)'
    )
    
    args = parser.parse_args()
    download_stanza_model(args.model_dir)
    download_fasttext_model()