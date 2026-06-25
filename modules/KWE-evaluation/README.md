

python -m evaluation.runner --dataset dataset.json --output ./evaluation/reports/6 --sample 100 --fasttext-path ./models/cc.ru.300.bin

python -m evaluation.runner --dataset dataset.json --fasttext-path ./models/cc.ru.300.bin --output ./evaluation/reports/8


```bash
# Все методы для source='480'
python extract_to_db.py

# Только RAKE и YAKE
python extract_to_db.py -m rake yake

# Corpus-based с IDF по всем 17k документам
python extract_to_db.py -m tfidf_corpus bm25_corpus --corpus-source all

# Corpus-based с IDF только по source='480'
python extract_to_db.py -m tfidf_corpus bm25_corpus --corpus-source 480

# С другим top_k
python extract_to_db.py -m yake textrank -k 50
```