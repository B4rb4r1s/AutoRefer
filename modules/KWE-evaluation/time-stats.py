import json
import os
from pathlib import Path

results_dir = Path('../KWE/_Results/results_16818')
times = []
errors = 0

for json_file in results_dir.glob('*.json'):
    try:
        with open(json_file, 'r') as f:
            data = json.load(f)

        if 'processing_meta' in data and 'time_seconds' in data['processing_meta']:
            times.append(data['processing_meta']['time_seconds'])
    except Exception as e:
        errors += 1

if times:
    avg_time = sum(times) / len(times)
    min_time = min(times)
    max_time = max(times)
    total_time = sum(times)

    print(f"Файлов обработано: {len(times)}")
    print(f"Ошибок чтения: {errors}")
    print(f"\n{'='*40}")
    print(f"СТАТИСТИКА ВРЕМЕНИ ОБРАБОТКИ KWE")
    print(f"{'='*40}")
    print(f"Среднее время:  {avg_time:.4f} сек ({avg_time*1000:.2f} мс)")
    print(f"Минимум:        {min_time:.4f} сек")
    print(f"Максимум:       {max_time:.4f} сек")
    print(f"Общее время:    {total_time:.2f} сек ({total_time/60:.2f} мин)")
    print(f"{'='*40}")
    print(f"Среднее время:  {avg_time:} сек ({avg_time*1000:} мс)")
    print(f"Минимум:        {min_time:} сек")
    print(f"Максимум:       {max_time:} сек")
    print(f"Общее время:    {total_time:} сек ({total_time/60:} мин)")
else:
    print("Файлы с данными о времени не найдены")