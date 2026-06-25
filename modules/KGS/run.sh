echo "Запуск всех моделей"
echa ""

# === По моделям ===
# bash runners/run_Qwen2.5.sh
# bash runners/run_Qwen3.sh
# bash runners/run_GigaChat.sh
# bash runners/run_YandexGPT.sh

# === По ключевым словам ===
bash runners/by_keywords/run_no_kw.sh
bash runners/by_keywords/run_kwe.sh

bash runners/by_keywords/run_ruTerm.sh
bash runners/by_keywords/run_TextRank.sh
bash runners/by_keywords/run_tfidf.sh

echo ""
echo "Готово!"