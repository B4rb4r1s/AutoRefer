
# echo "0. Аналитика базового корпуса через TSM (до пилота)"
# PYTHONPATH=. python scripts/tsm_analyze.py \
#     --source 480 \
#     --threshold-mode centered --tau 2.0 \
#     --lex-mode rougeL --rouge-measure p \
#     --sem-mode bertscore --bertscore-measure f \
#     --compression-unit chars \
#     --alpha 0.45 --beta 0.25 --gamma 0.15 --delta 0.15 \
#     --include-reference \
#     --output results/tsm_480_baseline.json \
#     --dump-rows results/tsm_480_rows.csv 2>&1 | tee tmp/tsm_analyze_0.log

# echo "1. Калибровка"
# PYTHONPATH=. python scripts/calibrate.py \
#     --config config.yaml \
#     --from-db --source 480 \
#     --lex-mode rougeL --rouge-measure p \
#     --sem-mode bertscore --bertscore-measure f \
#     --compression-unit chars \
#     --q-inf-mode asymmetric \
#     --outlier-tau 3.0 \
#     --bootstrap 1000 --kfold 5 \
#     --output calibration/calib_480.json 2>&1 | tee tmp/calibrate.log

# PYTHONPATH=. python scripts/calibrate.py \
#     --config config.yaml \
#     --from-db --source 480 \
#     --lex-mode rougeL --rouge-measure p \
#     --compression-unit chars \
#     --q-inf-mode asymmetric \
#     --lemmatize --classification-mode kernel --classification-alpha 10 \
#     --outlier-tau 3.0 --kfold 5 --bootstrap 1000 \
#     --output calibration/calib_480.json 2>&1 | tee tmp/calibrate.log


bash runners/stage0/kwe/run_full_kwe.sh
# bash runners/stage0/kwe/run_qwen2.5.sh
# bash runners/stage0/kwe/run_qwen3.sh
# bash runners/stage0/kwe/run_yandex.sh
# bash runners/stage0/kwe/run_gigachat.sh

# bash runners/stage0/ruterm/run_qwen2.5.sh
# bash runners/stage0/ruterm/run_qwen3.sh
# bash runners/stage0/ruterm/run_gigachat.sh
# bash runners/stage0/ruterm/run_yandex.sh

# bash runners/stage0/textrank/run_qwen2.5.sh
# bash runners/stage0/textrank/run_qwen3.sh
# bash runners/stage0/textrank/run_gigachat.sh
# bash runners/stage0/textrank/run_yandex.sh

# bash runners/stage0/spacy/run_qwen2.5.sh
# bash runners/stage0/spacy/run_qwen3.sh
# bash runners/stage0/spacy/run_gigachat.sh
# bash runners/stage0/spacy/run_yandex.sh

# bash runners/stage0/tfidf/run_qwen2.5.sh
# bash runners/stage0/tfidf/run_qwen3.sh
# bash runners/stage0/tfidf/run_gigachat.sh
# bash runners/stage0/tfidf/run_yandex.sh