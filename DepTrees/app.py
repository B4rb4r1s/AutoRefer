import json
import os
import time
from pathlib import Path

from flask import (Flask, render_template, request, redirect,
                   url_for, send_from_directory, flash)
from werkzeug.utils import secure_filename

from DepTree import nlp_stanza, visualize_with_graphviz_custom
from razdel import sentenize

app = Flask(__name__)
app.secret_key = os.urandom(24)

FIGURES_DIR = Path('DepTree-figures')
FIGURES_DIR.mkdir(exist_ok=True)

UPLOAD_EXTENSIONS = {'.txt', '.md'}
MAX_SENTENCES = 20
METADATA_FILE = FIGURES_DIR / 'metadata.json'


def _load_metadata() -> dict:
    if METADATA_FILE.exists():
        with open(METADATA_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}


def _save_metadata(data: dict):
    with open(METADATA_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    text = request.form.get('text', '').strip()
    file = request.files.get('file')

    # Если загружен файл, читаем текст из него
    if file and file.filename:
        ext = Path(file.filename).suffix.lower()
        if ext not in UPLOAD_EXTENSIONS:
            flash(f'Неподдерживаемый формат файла: {ext}. Допустимы: .txt, .md')
            return redirect(url_for('index'))
        text = file.read().decode('utf-8', errors='replace').strip()

    if not text:
        flash('Введите текст или загрузите файл.')
        return redirect(url_for('index'))

    max_sent = request.form.get('max_sentences', MAX_SENTENCES, type=int)
    max_sent = max(1, min(max_sent, MAX_SENTENCES))

    # Генерируем уникальный ID для этого запроса
    request_id = str(int(time.time() * 1000))

    metadata = _load_metadata()

    sentences_data = []
    for i, s in enumerate(sentenize(text)):
        if i >= max_sent:
            break
        doc = nlp_stanza(s.text)
        filename = f'dep_tree_{request_id}_{i}'
        visualize_with_graphviz_custom(doc, sentence_idx=0, filename=filename)
        png_name = f'{filename}.png'
        sentences_data.append({
            'text': s.text,
            'filename': png_name,
        })
        metadata[png_name] = s.text

    _save_metadata(metadata)

    return render_template('result.html', text=text, sentences=sentences_data,
                           request_id=request_id)


@app.route('/history')
def history():
    images = []
    if FIGURES_DIR.exists():
        for f in sorted(FIGURES_DIR.glob('*.png'), key=os.path.getmtime, reverse=True):
            images.append(f.name)
    metadata = _load_metadata()
    return render_template('history.html', images=images, metadata=metadata)


@app.route('/figures/<path:filename>')
def serve_figure(filename):
    return send_from_directory(FIGURES_DIR, filename)


@app.route('/download/<path:filename>')
def download(filename):
    return send_from_directory(FIGURES_DIR, filename, as_attachment=True)


@app.route('/delete/<path:filename>', methods=['POST'])
def delete(filename):
    filename = secure_filename(filename)
    filepath = FIGURES_DIR / filename
    if filepath.exists() and filepath.suffix == '.png':
        filepath.unlink()
        metadata = _load_metadata()
        metadata.pop(filename, None)
        _save_metadata(metadata)
        flash(f'Файл {filename} удалён.')
    else:
        flash(f'Файл {filename} не найден.')
    return redirect(url_for('history'))


@app.route('/delete_all', methods=['POST'])
def delete_all():
    count = 0
    for f in FIGURES_DIR.glob('*.png'):
        f.unlink()
        count += 1
    _save_metadata({})
    flash(f'Удалено файлов: {count}.')
    return redirect(url_for('history'))


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
