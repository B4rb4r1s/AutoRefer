import fasttext
import fasttext.util


def download_fasttext_model(lang: str = 'ru', output_dir: str = './models') -> str:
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
    download_fasttext_model()