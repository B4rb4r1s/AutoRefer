

# echo "TESTING RUN (3 samples)"
# python test_metrics.py \
#     --config config.yaml \
#     --source 480 \
#     --model-name "yandex/YandexGPT-5-Lite-8B-instruct" \
#     --model-version "no_keywords" \
#     --metrics compression_ratio_chars compression_ratio_words ROUGE-1 ROUGE-2 ROUGE-L BLEU chrF++ METEOR TER BERTScore \
#     --n 3 2>&1 | tee tmp/test_metrics.log

# python test_metrics.py \
#     --config config.yaml \
#     --source 480 \
#     --model-name "yandex/YandexGPT-5-Lite-8B-instruct" \
#     --model-version "extracted:KWE" \
#     --metrics compression_ratio_chars compression_ratio_words ROUGE-1 ROUGE-2 ROUGE-L BLEU chrF++ METEOR TER BERTScore \
#     --n 3 2>&1 | tee tmp/test_metrics.log



echo "========================"
echo "====== NO KEYWORDS ====="
echo "========================"


echo "metrics for Qwen/Qwen2.5-7B-Instruct"
# python evaluate.py \
#     --config config.yaml \
#     --source 480 \
#     --model-name "Qwen/Qwen2.5-7B-Instruct" --model-version "extracted:KWE" \
#     --metrics compression_ratio_chars compression_ratio_words ROUGE-1 ROUGE-2 ROUGE-L BLEU chrF++ METEOR TER BERTScore \
#     --output results/metrics.json 2>&1 | tee tmp/eva.log


echo "metrics for Qwen/Qwen3-8B"
# python evaluate.py \
#     --config config.yaml \
#     --source 480 \
#     --model-name "Qwen/Qwen3-8B" --model-version "no_keywords" \
#     --metrics compression_ratio_chars compression_ratio_words ROUGE-1 ROUGE-2 ROUGE-L BLEU chrF++ METEOR TER BERTScore \
#     --output results/metrics.json 2>&1 | tee tmp/eva.log


echo "metrics for ai-sage/GigaChat3-10B-A1.8B-bf16"
# python evaluate.py \
#     --config config.yaml \
#     --source 480 \
#     --model-name "ai-sage/GigaChat3-10B-A1.8B-bf16" --model-version "no_keywords" \
#     --metrics compression_ratio_chars compression_ratio_words ROUGE-1 ROUGE-2 ROUGE-L BLEU chrF++ METEOR TER BERTScore \
#     --output results/metrics.json 2>&1 | tee tmp/eva.log


echo "metrics for yandex/YandexGPT-5-Lite-8B-instruct"
# python evaluate.py \
#     --config config.yaml \
#     --source 480 \
#     --model-name "yandex/YandexGPT-5-Lite-8B-instruct" --model-version "no_keywords" \
#     --metrics compression_ratio_chars compression_ratio_words ROUGE-1 ROUGE-2 ROUGE-L BLEU chrF++ METEOR TER BERTScore \
#     --output results/metrics.json 2>&1 | tee tmp/eva.log


echo "metrics for IlyaGusev/saiga_llama3_8b"
python evaluate.py \
    --config config.yaml \
    --source 480 \
    --model-name "IlyaGusev/saiga_llama3_8b" --model-version "no_keywords" \
    --metrics compression_ratio_chars compression_ratio_words ROUGE-1 ROUGE-2 ROUGE-L BLEU chrF++ METEOR TER BERTScore \
    --output results/metrics.json 2>&1 | tee tmp/eva.log


echo "metrics for IlyaGusev/saiga_nemo_12b"
python evaluate.py \
    --config config.yaml \
    --source 480 \
    --model-name "IlyaGusev/saiga_nemo_12b" --model-version "no_keywords" \
    --metrics compression_ratio_chars compression_ratio_words ROUGE-1 ROUGE-2 ROUGE-L BLEU chrF++ METEOR TER BERTScore \
    --output results/metrics.json 2>&1 | tee tmp/eva.log


echo "-------------------------"
echo "----- Alter methods -----"
echo "-------------------------"

python evaluate.py \
    --config config.yaml \
    --source 480 \
    --model-name "textrank" --model-version "extractive" \
    --metrics compression_ratio_chars compression_ratio_words ROUGE-1 ROUGE-2 ROUGE-L BLEU chrF++ METEOR TER BERTScore \
    --output results/metrics.json 2>&1 | tee tmp/eva.log

python evaluate.py \
    --config config.yaml \
    --source 480 \
    --model-name "lexrank" --model-version "extractive" \
    --metrics compression_ratio_chars compression_ratio_words ROUGE-1 ROUGE-2 ROUGE-L BLEU chrF++ METEOR TER BERTScore \
    --output results/metrics.json 2>&1 | tee tmp/eva.log

python evaluate.py \
    --config config.yaml \
    --source 480 \
    --model-name "csebuetnlp/mT5_multilingual_XLSum" --model-version "abstractive" \
    --metrics compression_ratio_chars compression_ratio_words ROUGE-1 ROUGE-2 ROUGE-L BLEU chrF++ METEOR TER BERTScore \
    --output results/metrics.json 2>&1 | tee tmp/eva.log

python evaluate.py \
    --config config.yaml \
    --source 480 \
    --model-name "IlyaGusev/mbart_ru_sum_gazeta" --model-version "abstractive" \
    --metrics compression_ratio_chars compression_ratio_words ROUGE-1 ROUGE-2 ROUGE-L BLEU chrF++ METEOR TER BERTScore \
    --output results/metrics.json 2>&1 | tee tmp/eva.log

python evaluate.py \
    --config config.yaml \
    --source 480 \
    --model-name "IlyaGusev/rut5_base_sum_gazeta" --model-version "abstractive" \
    --metrics compression_ratio_chars compression_ratio_words ROUGE-1 ROUGE-2 ROUGE-L BLEU chrF++ METEOR TER BERTScore \
    --output results/metrics.json 2>&1 | tee tmp/eva.log

python evaluate.py \
    --config config.yaml \
    --source 480 \
    --model-name "utrobinmv/t5_summary_en_ru_zh_base_2048" --model-version "abstractive" \
    --metrics compression_ratio_chars compression_ratio_words ROUGE-1 ROUGE-2 ROUGE-L BLEU chrF++ METEOR TER BERTScore \
    --output results/metrics.json 2>&1 | tee tmp/eva.log


echo "========================"
echo "=== KWE calculations ==="
echo "========================"

# python evaluate.py \
#     --config config.yaml \
#     --source 480 \
#     --model-name "Qwen/Qwen2.5-7B-Instruct" --model-version "no_keywords" \
#     --metrics compression_ratio_chars compression_ratio_words ROUGE-1 ROUGE-2 ROUGE-L BLEU chrF++ METEOR TER BERTScore \
#     --output results/metrics.json 2>&1 | tee tmp/eva.log

# python evaluate.py \
#     --config config.yaml \
#     --source 480 \
#     --model-name "Qwen/Qwen3-8B" --model-version "extracted:KWE" \
#     --metrics compression_ratio_chars compression_ratio_words ROUGE-1 ROUGE-2 ROUGE-L BLEU chrF++ METEOR TER BERTScore \
#     --output results/metrics.json 2>&1 | tee tmp/eva.log

python evaluate.py \
    --config config.yaml \
    --source 480 \
    --model-name "ai-sage/GigaChat3-10B-A1.8B-bf16" --model-version "extracted:KWE" \
    --metrics compression_ratio_chars compression_ratio_words ROUGE-1 ROUGE-2 ROUGE-L BLEU chrF++ METEOR TER BERTScore \
    --output results/metrics.json 2>&1 | tee tmp/eva.log

python evaluate.py \
    --config config.yaml \
    --source 480 \
    --model-name "yandex/YandexGPT-5-Lite-8B-instruct" --model-version "extracted:KWE" \
    --metrics compression_ratio_chars compression_ratio_words ROUGE-1 ROUGE-2 ROUGE-L BLEU chrF++ METEOR TER BERTScore \
    --output results/metrics.json 2>&1 | tee tmp/eva.log

python evaluate.py \
    --config config.yaml \
    --source 480 \
    --model-name "IlyaGusev/saiga_llama3_8b" --model-version "extracted:KWE" \
    --metrics compression_ratio_chars compression_ratio_words ROUGE-1 ROUGE-2 ROUGE-L BLEU chrF++ METEOR TER BERTScore \
    --output results/metrics.json 2>&1 | tee tmp/eva.log

python evaluate.py \
    --config config.yaml \
    --source 480 \
    --model-name "IlyaGusev/saiga_nemo_12b" --model-version "extracted:KWE" \
    --metrics compression_ratio_chars compression_ratio_words ROUGE-1 ROUGE-2 ROUGE-L BLEU chrF++ METEOR TER BERTScore \
    --output results/metrics.json 2>&1 | tee tmp/eva.log

echo "repeater"
python evaluate.py \
    --config config.yaml \
    --source 480 \
    --model-name "Qwen/Qwen3-8B" --model-version "extracted:KWE" \
    --metrics compression_ratio_chars compression_ratio_words ROUGE-1 ROUGE-2 ROUGE-L BLEU chrF++ METEOR TER BERTScore \
    --output results/metrics.json 2>&1 | tee tmp/eva.log