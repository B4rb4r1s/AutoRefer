python3 runner.py \
    --dataset ./dataset-SM-17k.json \
    --fasttext-path ../KWE/models/cc.ru.300.bin \
    --sample 150 \
    --verbose \
    --output ./reports/03 1<&2 | tee ./tmp/runner.log