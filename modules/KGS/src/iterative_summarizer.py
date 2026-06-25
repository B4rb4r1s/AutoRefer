"""
iterative_summarizer.py — Итеративная генерация рефератов (Алгоритм 2.1).

Реализует метод диагностически-управляемой интеграции ключевых слов:
замкнутый контур «генерация → диагностика → коррекция параметров».

Использует:
  - prompt_library.py: Theta, build_prompt, apply_policy
  - diagnostics.py: diagnose, CalibrationParams, DiagnosticState
  - summarizer.py: generate_summary_from_theta (одиночная генерация)
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.diagnostics import (
    CalibrationParams,
    DiagnosticState,
    CLASS_BALANCED,
    CLASS_CODES,
    CLASS_NAMES,
    compute_compression_score,
    compute_lex_score,
    diagnose,
)
from src.prompt_library import (
    Theta,
    apply_policy,
    get_initial_theta,
    get_baseline_theta,
    select_edit_instruction,
)

logger = logging.getLogger(__name__)


# ============================================================================
# Канонические коды причин остановки
# ============================================================================

# Базовые причины (без класса). При reached_target=False к stop_reason
# добавляется код диагностического класса через разделитель "|",
# например: "t_max_reached|c2_copying".
STOP_REACHED_R_STAR = "reached_R_star"
STOP_Q_INF_EARLY = "q_inf_early_stop"
STOP_T_MAX = "t_max_reached"
STOP_STAGNATION = "stagnation"
# Политика вернула θ, идентичное текущему — повторная итерация дала бы тот же
# реферат, продолжать бессмысленно. Добавлено на этапе A пилота (апрель 2026)
# как страховка от идемпотентных веток apply_policy.
STOP_STUCK_THETA = "stuck_theta"


def _compose_stop_reason(base: str, reached_target: bool, diag_class: int) -> str:
    """Формирует итоговую строку stop_reason.

    Правило (по просьбе диссертанта): при reached_target=False в stop_reason
    дописывается код диагностического класса вида ``|c{N}_{slug}``, чтобы
    в метрических JSON было сразу видно, какой именно паттерн стал причиной
    неудачного останова.
    """
    if reached_target:
        return base
    code = CLASS_CODES.get(diag_class, f"c{diag_class}_unknown")
    return f"{base}|{code}"


# ============================================================================
# Раздел 1. Результат одной итерации
# ============================================================================

@dataclass
class IterationRecord:
    """Запись одной итерации контура управления.

    Соответствует триплету (r_t, s_t, Q_t) из шага 6 Алгоритма 2.1.
    """
    iteration: int
    theta: Dict[str, Any]       # вектор θ_t (сериализованный)
    summary_text: str           # реферат r_t
    z_lex: float
    z_sem: float
    z_comp: float
    # Сырые метрики, из которых получены z-отклонения — нужны для
    # анализа и финального JSON (ROUGE-L P, BERTScore F1, comp_ratio).
    # Семантика lex_score/comp_ratio согласована с calib.lex_mode /
    # calib.rouge_measure / calib.compression_unit / calib.lemmatize.
    lex_score: float = 0.0
    sem_score: float = 0.0
    comp_ratio: float = 0.0
    diagnostic_class: int = 0   # c_t
    class_name: str = ""
    class_code: str = ""        # ASCII-slug, например "c2_copying"
    q_inf: float = 0.0          # Q_inf(d, r_t)
    action_applied: str = ""    # описание действия π(c_t)
    prompt_tokens: int = 0
    # Режим генерации этой итерации:
    #   None    — обычный regenerate (E4 и нулевая итерация всех режимов);
    #   ключ EDIT_* — revise предыдущего черновика (E4-rev), фиксируется
    #   ради разделения «c2 исправлен через regenerate» vs «через revise»
    #   при анализе пилота.
    edit_mode: Optional[str] = None

    # Разбивка таймингов (сек).
    # generation_time_s — сумма всех этапов (для обратной совместимости).
    timing: Dict[str, float] = field(default_factory=dict)
    generation_time_s: float = 0.0


@dataclass
class IterativeResult:
    """Результат работы Алгоритма 2.1 для одного документа.

    Содержит итоговый реферат (best-so-far), полную траекторию
    итераций и метаинформацию для логирования.
    """
    best_summary: str                    # r* — лучший реферат
    best_q_inf: float                    # Q_inf(d, r*)
    best_iteration: int                  # индекс итерации с лучшим Q_inf
    total_iterations: int                # T_stop
    reached_target: bool                 # достиг ли R*
    stop_reason: str                     # причина остановки (с суффиксом класса при не-R*)
    trajectory: List[IterationRecord]    # полная история
    final_diagnostic_class: int          # класс последней итерации
    final_class_code: str                # ASCII-код класса последней итерации
    final_z: Dict[str, float] = field(default_factory=dict)   # z-отклонения финальной итерации
    best_z: Dict[str, float] = field(default_factory=dict)    # z-отклонения лучшей итерации
    total_time_s: float = 0.0            # полное время обработки (wall-clock)
    timing: Dict[str, float] = field(default_factory=dict)    # агрегированный бюджет времени


# ============================================================================
# Раздел 2. Алгоритм 2.1 — итеративная генерация
# ============================================================================

def iterative_generate(
    generate_fn,
    compute_bertscore_fn,
    document_text: str,
    keywords_ranked: List[str],
    calib_params: CalibrationParams,
    theta_0: Optional[Theta] = None,
    t_max: int = 5,
    stagnation_window: int = 3,
    stagnation_eps: float = 0.01,
    revise_classes: Optional[frozenset] = None,
) -> IterativeResult:
    """Алгоритм 2.1: диагностически-управляемая итеративная генерация.

    Args:
        generate_fn: функция генерации одного реферата.
            Сигнатура: (document_text, keywords_ranked, theta, *,
                       previous_summary=None, edit_instruction=None)
                      -> (summary_text, prompt_tokens).
            Аргументы previous_summary/edit_instruction опциональны: для
            режимов E2/E3/E4/E2-4 они всегда None и могут быть проигнорированы
            адаптером. Для режима E4-rev адаптер должен пробросить их в
            generate_summary_from_theta.
        compute_bertscore_fn: функция вычисления BERTScore F1.
            Сигнатура: (text_a, text_b) -> float
        document_text: текст научной статьи d
        keywords_ranked: ключевые слова K(d), отсортированные по убыванию веса
        calib_params: параметры калибровки (μ^OA, σ^OA)
        theta_0: начальные параметры запроса (None = get_initial_theta())
        t_max: максимальное число итераций T_max
        stagnation_window: окно стагнации W
        stagnation_eps: порог значимого улучшения ε
        revise_classes: множество классов 2..6, для которых после диагностики
            на следующей итерации применяется revise (черновик → правка).
            None или пустое — чистый regenerate-режим (E4 как раньше).

    Returns:
        IterativeResult с лучшим рефератом и полной траекторией.
    """
    if theta_0 is None:
        theta_0 = get_initial_theta()

    theta = Theta(**theta_0.to_dict())
    trajectory: List[IterationRecord] = []
    class_history: List[int] = []
    best_q_inf = -1.0
    best_idx = 0
    stop_base: str = ""
    total_start = time.time()

    # Агрегированные тайминги по этапам (секунды, суммарно по всем итерациям)
    t_generate_total = 0.0
    t_bertscore_total = 0.0
    t_diagnose_total = 0.0

    # Состояние, переносимое между итерациями для revise-режима.
    # Для t=0 всегда regenerate: предыдущего черновика просто нет.
    prev_summary_for_next: Optional[str] = None
    edit_instruction_for_next: Optional[str] = None

    for t in range(t_max):
        # --- Шаг 2-3: генерация реферата ---
        # На итерациях t≥1, если предыдущий класс попал в revise_classes,
        # generate_fn вызывается с previous_summary + edit_instruction —
        # т.е. промпт собирается через build_edit_prompt вместо build_prompt.
        # При regenerate-итерации kwargs НЕ передаём — это сохраняет
        # обратную совместимость со старыми generate_fn без revise-аргументов
        # (мок-тесты, legacy-обёртки).
        current_edit_mode = edit_instruction_for_next
        t_gen_start = time.time()
        if current_edit_mode is not None:
            summary_text, prompt_tokens = generate_fn(
                document_text, keywords_ranked, theta,
                previous_summary=prev_summary_for_next,
                edit_instruction=current_edit_mode,
            )
        else:
            summary_text, prompt_tokens = generate_fn(
                document_text, keywords_ranked, theta,
            )
        t_generate = time.time() - t_gen_start
        t_generate_total += t_generate

        # --- Шаг 4a: лексические/компрессионные метрики (дешёвые) ---
        # Вид метрик диктуется calibration-файлом: iterative-код не должен
        # хардкодить «ROUGE-1 F1 / words», иначе при смене калибровки
        # получается скрытое рассогласование с μ/σ (см. Stage B.0).
        lex_score = compute_lex_score(document_text, summary_text, calib_params)
        comp_ratio = compute_compression_score(document_text, summary_text, calib_params)

        # --- Шаг 4b: BERTScore (основная тяжёлая часть после генерации) ---
        t_bs_start = time.time()
        sem_score = compute_bertscore_fn(document_text, summary_text)
        t_bertscore = time.time() - t_bs_start
        t_bertscore_total += t_bertscore

        # --- Шаг 4c-5: диагностическое состояние и Q_inf ---
        t_diag_start = time.time()
        state = diagnose(lex_score, sem_score, comp_ratio, calib_params)
        t_diagnose = time.time() - t_diag_start
        t_diagnose_total += t_diagnose

        iter_time = t_generate + t_bertscore + t_diagnose
        class_code = CLASS_CODES.get(state.diagnostic_class, f"c{state.diagnostic_class}_unknown")

        # --- Шаг 6: сохраняем запись итерации ---
        record = IterationRecord(
            iteration=t,
            theta=theta.to_dict(),
            summary_text=summary_text,
            z_lex=state.z_lex,
            z_sem=state.z_sem,
            z_comp=state.z_comp,
            lex_score=lex_score,
            sem_score=sem_score,
            comp_ratio=comp_ratio,
            diagnostic_class=state.diagnostic_class,
            class_name=CLASS_NAMES.get(state.diagnostic_class, "?"),
            class_code=class_code,
            q_inf=state.q_inf,
            action_applied="",
            prompt_tokens=prompt_tokens,
            edit_mode=current_edit_mode,
            timing={
                "total": iter_time,
                "generate": t_generate,
                "bertscore": t_bertscore,
                "diagnose": t_diagnose,
            },
            generation_time_s=iter_time,
        )
        trajectory.append(record)
        class_history.append(state.diagnostic_class)

        # Обновляем best-so-far
        if state.q_inf > best_q_inf:
            best_q_inf = state.q_inf
            best_idx = t

        # mode-tag отражает, regenerate-итерация или revise (с указанием
        # edit-инструкции). Нужен для восстановления хронологии классов и
        # действий по логу постфактум, без открытия JSON-траектории.
        mode_tag = "regen" if current_edit_mode is None else f"revise:{current_edit_mode}"
        logger.info(
            "Итерация %d/%d [%s]: class=%s, Q_inf=%.4f, "
            "z=(lex=%.2f, sem=%.2f, comp=%.2f), "
            "lex=%.3f sem=%.3f comp=%.3f, best_so_far=%.4f "
            "[%.1fs = gen %.1f + bs %.1f + diag %.2f]",
            t + 1, t_max, mode_tag,
            CLASS_NAMES.get(state.diagnostic_class, "?"),
            state.q_inf, state.z_lex, state.z_sem, state.z_comp,
            lex_score, sem_score, comp_ratio,
            best_q_inf, iter_time, t_generate, t_bertscore, t_diagnose,
        )

        # --- Шаг 7-8: проверка условий остановки ---

        # (i) Сбалансированный реферат — попадание в R*
        if state.diagnostic_class == CLASS_BALANCED:
            stop_base = STOP_REACHED_R_STAR
            logger.info("Остановка: реферат попал в область R*")
            break

        # (vi) Ранний останов по Q_inf (90-й перцентиль)
        if state.q_inf >= calib_params.q_inf_early_stop:
            stop_base = STOP_Q_INF_EARLY
            logger.info(
                "Ранний останов: Q_inf=%.4f >= порог %.4f",
                state.q_inf, calib_params.q_inf_early_stop,
            )
            break

        # (ii) Предел итераций
        if t >= t_max - 1:
            stop_base = STOP_T_MAX
            logger.info("Остановка: достигнут предел итераций T_max=%d", t_max)
            break

        # (iii) Стагнация — отсутствие улучшения за W итераций
        if t >= stagnation_window:
            recent_best = max(r.q_inf for r in trajectory[-stagnation_window:])
            older_best = max(r.q_inf for r in trajectory[:-stagnation_window])
            if recent_best - older_best < stagnation_eps:
                stop_base = STOP_STAGNATION
                logger.info(
                    "Остановка: стагнация (улучшение %.4f < ε=%.4f за %d итераций)",
                    recent_best - older_best, stagnation_eps, stagnation_window,
                )
                break

        # --- Шаг 9: применить политику ---
        # Пробрасываем theta_0 — политика опирается на стартовую цель
        # (target_words) для расчёта адаптивных границ коридора и шага Δw.
        new_theta = apply_policy(
            theta,
            diagnostic_class=state.diagnostic_class,
            z_lex=state.z_lex,
            z_sem=state.z_sem,
            z_comp=state.z_comp,
            class_history=class_history,
            theta_0=theta_0,
        )

        action_desc = _describe_action(theta, new_theta, state.diagnostic_class)
        record.action_applied = action_desc
        logger.info("  Действие: %s", action_desc)

        # (iv) Защита от идемпотентной политики — если θ не изменилась
        # И на следующей итерации не планируется revise, петля даст тот же
        # реферат. В revise-режиме это НЕ так: даже при тождественном θ
        # edit-промпт по-другому формирует запрос (видит черновик), поэтому
        # stuck_theta не срабатывает.
        next_edit_instruction = select_edit_instruction(
            state.diagnostic_class, revise_classes,
        )
        will_revise_next = next_edit_instruction is not None

        if new_theta.to_dict() == theta.to_dict() and not will_revise_next:
            stop_base = STOP_STUCK_THETA
            record.action_applied = action_desc + " [θ не изменилась → останов]"
            logger.warning(
                "Остановка: политика вернула идентичное θ "
                "(class=%s, t=%d). Проверьте диапазоны Δk/Δτ/target_words.",
                CLASS_NAMES.get(state.diagnostic_class, "?"), t + 1,
            )
            break

        theta = new_theta
        # Готовим состояние для t+1. prev_summary и edit_instruction связаны:
        # либо оба заданы (revise-итерация), либо оба None (regenerate). Это
        # же ограничение валидируется в generate_summary_from_theta — половин-
        # чатый вызов считаем ошибкой.
        if next_edit_instruction is not None:
            prev_summary_for_next = summary_text
            edit_instruction_for_next = next_edit_instruction
        else:
            prev_summary_for_next = None
            edit_instruction_for_next = None

    total_time = time.time() - total_start

    # --- Агрегируем итоги ---
    if not stop_base:
        stop_base = STOP_T_MAX

    final_record = trajectory[-1]
    best_record = trajectory[best_idx]
    reached_target = final_record.diagnostic_class == CLASS_BALANCED

    stop_reason = _compose_stop_reason(
        stop_base, reached_target, final_record.diagnostic_class,
    )

    n = len(trajectory)
    timing = {
        "total_s": total_time,
        "mean_iteration_s": (total_time / n) if n else 0.0,
        "generate_s": t_generate_total,
        "bertscore_s": t_bertscore_total,
        "diagnose_s": t_diagnose_total,
    }

    return IterativeResult(
        best_summary=best_record.summary_text,
        best_q_inf=best_q_inf,
        best_iteration=best_idx,
        total_iterations=n,
        reached_target=reached_target,
        stop_reason=stop_reason,
        trajectory=trajectory,
        final_diagnostic_class=final_record.diagnostic_class,
        final_class_code=final_record.class_code,
        final_z={
            "lex": final_record.z_lex,
            "sem": final_record.z_sem,
            "comp": final_record.z_comp,
        },
        best_z={
            "lex": best_record.z_lex,
            "sem": best_record.z_sem,
            "comp": best_record.z_comp,
        },
        total_time_s=total_time,
        timing=timing,
    )


def _describe_action(old: Theta, new: Theta, diag_class: int) -> str:
    """Формирует текстовое описание применённого действия."""
    parts = [f"c{diag_class}({CLASS_NAMES.get(diag_class, '?')})"]
    if old.instruction != new.instruction:
        parts.append(f"ι: {old.instruction}→{new.instruction}")
    if old.format != new.format:
        parts.append(f"f: {old.format}→{new.format}")
    if old.k != new.k:
        parts.append(f"k: {old.k}→{new.k}")
    if abs(old.temperature - new.temperature) > 1e-4:
        parts.append(f"τ: {old.temperature:.2f}→{new.temperature:.2f}")
    if old.target_words != new.target_words:
        parts.append(f"words: {old.target_words}→{new.target_words}")
    return ", ".join(parts)


# ============================================================================
# Раздел 3. Однопроходная генерация (обёртка для E2/E3)
# ============================================================================

def single_pass_generate(
    generate_fn,
    compute_bertscore_fn,
    document_text: str,
    keywords_ranked: List[str],
    calib_params: CalibrationParams,
    theta: Optional[Theta] = None,
) -> IterativeResult:
    """Однопроходная генерация (E2 без КС или E3 с КС).

    Эквивалентна iterative_generate с t_max=1, но более эффективна.

    Returns:
        IterativeResult с одной итерацией.
    """
    return iterative_generate(
        generate_fn=generate_fn,
        compute_bertscore_fn=compute_bertscore_fn,
        document_text=document_text,
        keywords_ranked=keywords_ranked,
        calib_params=calib_params,
        theta_0=theta,
        t_max=1,
    )


# ============================================================================
# Раздел 4. Сериализация траектории
# ============================================================================

def trajectory_to_dict(result: IterativeResult) -> Dict[str, Any]:
    """Сериализует IterativeResult в словарь для JSON/БД.

    Расширенный формат (с апреля 2026):
      - stop_reason: при reached_target=False содержит суффикс класса,
        например "t_max_reached|c2_copying".
      - final_z / best_z: z-отклонения по трём осям для финальной и
        лучшей итерации.
      - timing: агрегированный бюджет времени (total/mean_iteration/
        generate/bertscore/diagnose).
      - каждая итерация также несёт свой блок timing.
    """
    return {
        "best_summary": result.best_summary,
        "best_q_inf": round(result.best_q_inf, 4),
        "best_iteration": result.best_iteration,
        "total_iterations": result.total_iterations,
        "reached_target": result.reached_target,
        "stop_reason": result.stop_reason,
        "final_diagnostic_class": result.final_diagnostic_class,
        "final_class_code": result.final_class_code,
        "final_z": {k: round(v, 4) for k, v in result.final_z.items()},
        "best_z": {k: round(v, 4) for k, v in result.best_z.items()},
        "total_time_s": round(result.total_time_s, 2),
        "timing": {k: round(v, 3) for k, v in result.timing.items()},
        "trajectory": [
            {
                "iteration": r.iteration,
                "theta": r.theta,
                "summary_text": r.summary_text,
                "summary_chars": len(r.summary_text),
                "summary_length_words": len(r.summary_text.split()),
                "lex_score": round(r.lex_score, 4),
                "sem_score": round(r.sem_score, 4),
                "comp_ratio": round(r.comp_ratio, 4),
                "z_lex": round(r.z_lex, 4),
                "z_sem": round(r.z_sem, 4),
                "z_comp": round(r.z_comp, 4),
                "diagnostic_class": r.diagnostic_class,
                "class_name": r.class_name,
                "class_code": r.class_code,
                "q_inf": round(r.q_inf, 4),
                "action_applied": r.action_applied,
                "prompt_tokens": r.prompt_tokens,
                "edit_mode": r.edit_mode,
                "generation_time_s": round(r.generation_time_s, 2),
                "timing": {k: round(v, 3) for k, v in r.timing.items()},
            }
            for r in result.trajectory
        ],
    }
