"""TSM — сервис диагностической оценки качества машинных рефератов.

Состав (бриф §0):
    q_kernel.py    — логическое ядро: ядро штрафа, пороги, классификация, Q (Ф1).
    metrics.py     — базовые метрики ROUGE-L / BERTScore / сжатие (Ф2).
    calibration.py — построение калибровочного профиля (Ф3).
    profile.py     — схема профиля, загрузка/сохранение, fail-fast проверка.
    db.py          — запись метрик в общую БД (строго по DB_DSN).
    api.py         — FastAPI: /diagnose, /diagnose/from-metrics, /calibrate, /profiles, /health.
    config.py      — значения по умолчанию (энкодер, устройство, h_x, β, α).
"""
