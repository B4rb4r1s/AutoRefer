"""loop.py — итерационный цикл с обратной связью (бриф §4). СКЕЛЕТ → Ф3.

Один алгоритм на все режимы (E1–E5) выбором параметров. На каждой итерации:
  1. p_t = T(d, K, θ_t) → r_t от генератора (generator.generate);
  2. TSM POST /diagnose(d, r_t, profile_id) → z, class c_t, Q_t;
  3. запись (r_t, θ_t, z, c_t, Q_t, действие) в траекторию H;
  4. проверка условий завершения;
  5. если не завершено — политика θ_{t+1} = ψ(θ_t, π(c_t)), clamp в Θ.
Финал — best-so-far: r* = argmax_t Q_t, гарантия не-ухудшения (бриф §4).

Тело — Ф3 (перенос логики из `.old/KGS/src/iterative_summarizer.py`, но БЕЗ
локальных метрик: z/class/Q берутся из TSM). Проверяется на dummy-генераторе и
dummy-TSM без GPU и без поднятого TSM.
"""

from __future__ import annotations

# Канонические причины останова (бриф §4). Данные фиксируем в Ф0.
STOP_TARGET = "reached_target"      # (i)   c_t = c1
STOP_Q_EARLY = "q_early_stop"       # (ii)  Q_t ≥ порог раннего останова
STOP_T_MAX = "t_max_reached"        # (iii) исчерпан T_max
STOP_STAGNATION = "stagnation"      # (iv)  нет прироста max Q за окно
STOP_STUCK_THETA = "stuck_theta"    # (v)   политика не изменила θ и правки нет


def run_loop(generator, tsm_client, resolved, settings):
    """Прогон единого цикла для одного документа → IterateResponse (Ф3).

    Args:
        generator: объект с методом generate(messages, decoding) (изоляция LLM);
        tsm_client: клиент TSM /diagnose (единственный источник z/class/Q);
        resolved: разрешённая конфигурация запуска (modes.resolve_run_config);
        settings: конфиг (границы Θ, T_max, окно стагнации).
    """
    raise NotImplementedError("Итерационный цикл — Ф3")
