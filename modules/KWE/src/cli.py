"""
Command-line interface for keyword extraction
"""
import click
import json
import os
from pathlib import Path
from typing import Optional

from .kwe_types import Document
from .config import load_config
from .service import KeywordExtractionService


@click.group()
def cli():
    """Keyword Extraction CLI"""
    pass


@cli.command()
@click.option('--input', '-i', required=True, help='Input text file path')
@click.option('--output', '-o', help='Output JSON file path (default: stdout)')
@click.option('--config', '-c', help='Config YAML file path')
@click.option('--doc-id', help='Document ID (default: filename)')
@click.option('--top-k', type=int, help='Return only top K keywords')
def extract(input: str, output: Optional[str], config: Optional[str], 
           doc_id: Optional[str], top_k: Optional[int]):
    """
    Extract keywords from a single document
    """
    # Load configuration
    cfg = load_config(config)
    if top_k:
        cfg.top_k = top_k
    
    # Initialize service
    service = KeywordExtractionService(cfg)
    
    # Read input file
    with open(input, 'r', encoding='utf-8') as f:
        text = f.read()
    
    # Generate doc_id from filename if not provided
    if not doc_id:
        doc_id = Path(input).stem
    
    # Create document and extract
    doc = Document(doc_id=doc_id, text=text)
    result = service.extract(doc)
    
    # Convert to dict for JSON serialization
    result_dict = result.model_dump()
    
    # Output
    if output:
        with open(output, 'w', encoding='utf-8') as f:
            json.dump(result_dict, f, ensure_ascii=False, indent=2)
        click.echo(f"Results saved to {output}")
    else:
        click.echo(json.dumps(result_dict, ensure_ascii=False, indent=2))


@cli.command()
@click.option('--input-dir', '-i', required=True, help='Input directory with text files')
@click.option('--output-dir', '-o', required=True, help='Output directory for JSON files')
@click.option('--config', '-c', help='Config YAML file path')
@click.option('--pattern', default='*.txt', help='File pattern to match (default: *.txt)')
@click.option('--top-k', type=int, help='Return only top K keywords')
def bulk(input_dir: str, output_dir: str, config: Optional[str], 
        pattern: str, top_k: Optional[int]):
    """
    Extract keywords from multiple documents in a directory
    """
    # Load configuration
    cfg = load_config(config)
    if top_k:
        cfg.top_k = top_k
    
    # Initialize service
    service = KeywordExtractionService(cfg)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Find all matching files
    input_path = Path(input_dir)
    files = list(input_path.glob(pattern))
    
    if not files:
        click.echo(f"No files matching '{pattern}' found in {input_dir}")
        return
    
    click.echo(f"Processing {len(files)} files...")
    
    # Process each file
    with click.progressbar(files, label='Extracting keywords') as bar:
        for file_path in bar:
            # Read file
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
            
            # Extract keywords
            doc_id = file_path.stem
            doc = Document(doc_id=doc_id, text=text)
            result = service.extract(doc)
            
            # Save output
            output_file = Path(output_dir) / f"{doc_id}.json"
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(result.model_dump(), f, ensure_ascii=False, indent=2)
    
    click.echo(f"\nDone! Results saved to {output_dir}/")


@cli.command()
def version():
    """Show version information"""
    click.echo("Keyword Extraction PoC v0.1.0")
    click.echo("Python implementation with pymorphy2")


if __name__ == '__main__':
    cli()