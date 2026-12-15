"""loop.py — итерационный цикл с обратной связью (бриф §4).

Один алгоритм на все режимы (E1–E5) выбором параметров (ResolvedRun). На каждой
итерации:
  1. p_t = T(d, K, θ_t) → r_t от генератора (generator.generate);
  2. TSM POST /diagnose(d, r_t, profile_id) → z, class c_t, Q_t;
  3. запись (r_t, θ_t, z, c_t, Q_t, действие) в траекторию H;
  4. проверка условий завершения;
  5. если не завершено — политика θ_{t+1} = ψ(θ_t, π(c_t)), уже с clamp в Θ.
Финальный отбор R0/R1 выполняется после останова.

KGS не считает метрики: z/class/Q берутся из TSM. Флаги ResolvedRun:
- use_keywords=False → в запрос не подаются термины (K пустой, формат не важен);
- use_feedback=False → однопроходный режим (T_max=1, без политики);
- revise=True → на итерациях коррекции передаётся предыдущий реферат (E5).
"""

from __future__ import annotations

import math
from time import perf_counter

from .accounting import BudgetExceeded, GenerationError, Ledger, accounting, digest
from .selection import select_candidate
from .generator import _RetryingGenerator

from .tsm_client import TSMError
from .config import settings
from .policy import apply_policy
from .prompt import build_prompt, build_revise_prompt
from .registries import default_length_for
from .schemas import IterateResponse, IterationRecord, Theta

POLICY_VERSION = "kgs-v2"

# Канонические причины останова (бриф §4).
STOP_TARGET = "reached_target"      # (i)   c_t = c1
STOP_Q_EARLY = "q_early_stop"       # (ii)  Q_t ≥ порог раннего останова
STOP_T_MAX = "t_max_reached"        # (iii) исчерпан T_max
STOP_STAGNATION = "stagnation"      # (iv)  нет прироста max Q за окно
STOP_STUCK_THETA = "stuck_theta"    # (v)   политика не изменила θ и правки нет
STOP_SINGLE_PASS = "single_pass"    # (vi)  однопроходно без диагноза (lang=en)


def _describe_action(old: Theta, new: Theta, diag_class: str) -> str:
    """Текстовое описание применённого действия π(c) (для траектории)."""
    parts = [diag_class]
    if old.instruction != new.instruction:
        parts.append(f"ι:{old.instruction}→{new.instruction}")
    if old.fmt != new.fmt:
        parts.append(f"f:{old.fmt}→{new.fmt}")
    if old.k != new.k:
        parts.append(f"k:{old.k}→{new.k}")
    if abs(old.temperature - new.temperature) > 1e-4:
        parts.append(f"τ:{old.temperature:.2f}→{new.temperature:.2f}")
    if old.target_words != new.target_words:
        parts.append(f"s:{old.target_words}→{new.target_words}")
    return ", ".join(parts)


def _decoding_for(theta: Theta, think: bool | None = None,
                  num_ctx: int | None = None, lang: str = "ru", settings=settings) -> dict:
    """Параметры декодирования: базовые из конфига + τ и целевая длина из θ.

    ``think`` (reasoning вкл/выкл) и ``num_ctx`` (контекстное окно Ollama) —
    параметры генерации на запрос, не часть θ; None → генератор берёт дефолт
    (enable_thinking для think, максимум модели для num_ctx). ``lang`` (ru|en)
    задаёт целевой язык проверки вывода генератором."""
    dec = settings.decoding_params(theta.temperature)
    dec["target_words"] = theta.target_words or default_length_for(theta.instruction)
    dec["think"] = think
    dec["num_ctx"] = num_ctx
    dec["lang"] = lang
    return dec


def run_loop(generator, tsm_client, run, settings=settings) -> IterateResponse:
    """Прогон единого цикла для одного документа → IterateResponse (бриф §4).

    Args:
        generator: объект с методом generate(messages, decoding) (изоляция LLM);
        tsm_client: клиент TSM /diagnose (единственный источник z/class/Q);
        run: ResolvedRun — разрешённая конфигурация запуска;
        settings: конфиг (границы Θ, окно стагнации, порог раннего останова).
    """
    limits = [n for n in (settings.max_generation_requests, run.max_generation_requests)
              if n is not None]
    if isinstance(generator, _RetryingGenerator):
        # Without an explicit ceiling retain the backend retry envelope.
        steps = run.t_max if run.use_feedback and run.diagnose else 1
        limits.append(steps * (generator.max_retries + 1) * (generator.length_escalate_tries + 1) + 2)
        if generator.request_limit is not None:
            limits.append(generator.request_limit)
    ledger = Ledger(digest(run.original_text), getattr(generator, "id", "unknown"),
                    getattr(generator, "backend", "unknown"), min(limits, default=None),
                    run.seed if run.seed is not None else getattr(generator, "seed", None) or 0,
                    run.repeat, run.profile_id)
    trajectory = []
    with accounting(ledger):
        try:
            return _execute(generator, tsm_client, run, settings, ledger, trajectory)
        except (GenerationError, TSMError) as exc:
            exc.accounting = ledger.report()
            exc.trajectory = [r.model_dump(by_alias=True) for r in trajectory]
            raise


def _execute(generator, tsm_client, run, settings, ledger, trajectory):
    theta = run.theta0
    keywords = run.keywords if run.use_keywords else []
    # Диагноз выключен (lang=en) → однопроходно, без TSM и политики.
    diagnose = getattr(run, "diagnose", True)
    lang = getattr(run, "lang", "ru")
    t_max = run.t_max if (run.use_feedback and diagnose) else 1

    # Целевая длина для ОЦЕНКИ — исходная, заданная оператором (θ₀). Политика
    # меняет theta.target_words только для УПРАВЛЕНИЯ генерацией; качество (Q) и
    # класс всегда меряются относительно того, что запросил оператор, иначе
    # реферат нужной (исходной) длины на поздней итерации оценивался бы
    # относительно раздутой политикой цели.
    eval_target_words = run.operator_target_words or run.theta0.target_words
    stop_reason = STOP_T_MAX

    def request(state, draft=None):
        opts = dict(lang=lang, aspect=run.aspect, prompts=run.prompts)
        if run.revise and draft is not None:
            messages = build_revise_prompt(state, run.original_text, keywords, draft, **opts)
        else:
            messages = build_prompt(state, run.original_text, keywords, **opts)
        return messages, _decoding_for(state, run.think, run.num_ctx, lang, settings)

    def effective(dec):
        # target_words itself is not sent by real backends, only token limits.
        if isinstance(generator, _RetryingGenerator):
            limits = generator._resolve_length(dec)
            return dec["temperature"], limits if ledger.backend == "transformers" else limits[0]
        return dec

    messages, decoding = request(theta)
    for t in range(t_max):
        ledger.iteration = t
        ledger.reason = "feedback" if t else "initial"
        _t = perf_counter()
        try:
            summary = generator.generate(messages, decoding)
        except GenerationError as exc:
            if not trajectory:
                raise
            stop_reason = "request_budget" if isinstance(exc, BudgetExceeded) else "generation_failed"
            break
        gen_s = perf_counter() - _t

        # 2. Диагностика в TSM (единственный источник метрики). Для lang=en
        # диагноза нет — генерируем один реферат и завершаем (без класса/Q/z).
        if not diagnose:
            trajectory.append(IterationRecord(
                iteration=t, theta=theta, summary_text=summary,
                z=None, diag_class=None, q=None,
                seconds=gen_s, gen_seconds=gen_s, diag_seconds=0.0,
                action="single_pass",
            ))
            stop_reason = STOP_SINGLE_PASS
            break

        # На ось сжатия передаём ИСХОДНУЮ цель оператора (θ₀), а не «уплывшую»
        # политикой theta.target_words: генерацию политика раздувает намеренно,
        # но оценка должна оставаться относительно запрошенной длины.
        _t = perf_counter()
        expected = {}
        if run.expected_encoder:
            expected["expected_encoder"] = run.expected_encoder
        if trajectory and trajectory[0].profile_revision:
            expected["expected_revision"] = trajectory[0].profile_revision
        with ledger.service("tsm/diagnose"):
            diag = tsm_client.diagnose(run.original_text, summary, run.profile_id,
                                       target_words=eval_target_words, **expected)
            if (diag.q is None or not math.isfinite(diag.q) or not 0 <= diag.q <= 1
                    or diag.diag_class not in ("c1", "c2", "c3", "c4", "c5", "c6", "c7")
                    or diag.z is None or not all(map(math.isfinite, diag.z.model_dump().values()))):
                raise TSMError("Некорректный диагноз TSM")
            if trajectory and (diag.profile_revision != trajectory[0].profile_revision
                               or diag.encoder != trajectory[0].encoder):
                raise TSMError("Профиль изменился между итерациями. Запустите прогон повторно.")
        if not trajectory:
            ledger.revision = diag.profile_revision
            for row in ledger.attempts:
                row["profile_revision"] = ledger.revision
        diag_s = perf_counter() - _t

        # 3. Запись итерации в траекторию H.
        record = IterationRecord(
            iteration=t, theta=theta, summary_text=summary,
            profile_id=run.profile_id, encoder=diag.encoder,
            profile_revision=diag.profile_revision, metrics=diag.metrics,
            z=diag.z, diag_class=diag.diag_class, q=diag.q,
            seconds=gen_s + diag_s, gen_seconds=gen_s, diag_seconds=diag_s,
        )
        trajectory.append(record)
        # 4. Условия завершения (любое).
        if diag.diag_class == "c1":
            stop_reason = STOP_TARGET
            break
        if settings.q_early_stop is not None and diag.q >= settings.q_early_stop:
            stop_reason = STOP_Q_EARLY
            break
        if t >= t_max - 1:
            stop_reason = STOP_T_MAX
            break
        if t >= settings.stagnation_window:
            recent = max(r.q for r in trajectory)
            older = max(r.q for r in trajectory[:-settings.stagnation_window])
            if recent - older < settings.stagnation_eps:
                stop_reason = STOP_STAGNATION
                break

        # 5. Политика: θ_{t+1} = ψ(θ_t, π(c_t)) (уже с clamp в Θ).
        class_history = [r.diag_class for r in trajectory[:-1]]
        new_theta = apply_policy(theta, diag.diag_class, diag.z, class_history, settings=settings)
        record.action = _describe_action(theta, new_theta, diag.diag_class)

        next_messages, next_decoding = request(new_theta, summary)
        record.theta_changed = new_theta != theta
        record.request_changed = (next_messages != messages
                                  or effective(next_decoding) != effective(decoding))
        if not record.request_changed:
            stop_reason = "unchanged_request" if record.theta_changed else STOP_STUCK_THETA
            record.action += " [запрос не изменился]"
            break
        messages, decoding, theta = next_messages, next_decoding, new_theta

    best = select_candidate(trajectory) if diagnose else trajectory[0]
    selected = select_candidate(trajectory, run.selection_strategy) if diagnose else best
    # Без диагноза (lang=en) Q* и «достигнута цель» не определены.
    reached = (trajectory[-1].diag_class == "c1") if diagnose else None

    return IterateResponse(
        best_summary=best.summary_text,
        best_q=best.q, best_iteration=best.iteration,
        selected_summary=selected.summary_text, selected_iteration=selected.iteration,
        selected_q=selected.q, selected_class=selected.diag_class,
        last_class=trajectory[-1].diag_class,
        ever_reached_target=any(r.diag_class == "c1" for r in trajectory) if diagnose else None,
        policy_version=POLICY_VERSION, selection_strategy=run.selection_strategy,
        accounting=ledger.report(),
        total_iterations=len(trajectory),
        reached_target=reached,
        stop_reason=stop_reason,
        trajectory=trajectory,
        resolved={
            "mode": run.mode,
            "policy_version": POLICY_VERSION,
            "selection_strategy": run.selection_strategy,
            "operator_target_words": eval_target_words,
            "stagnation_window": settings.stagnation_window,
            "stagnation_eps": settings.stagnation_eps,
            "max_generation_requests": ledger.limit,
            "seed": ledger.seed, "repeat": ledger.repeat,
            "lang": lang,
            "diagnose": diagnose,
            "profile_id": best.profile_id,
            "encoder": best.encoder,
            "profile_revision": best.profile_revision,
            "use_keywords": run.use_keywords,
            "use_feedback": run.use_feedback,
            "revise": run.revise,
            "t_max": t_max,
            "theta0": run.theta0.model_dump(),
            "model": getattr(generator, "id", None),
            "backend": getattr(generator, "backend", None),
            "think": run.think,
            "num_ctx": run.num_ctx,
            "q_early_stop": settings.q_early_stop,
            **({"aspect": run.aspect} if run.aspect is not None else {}),
            **({"prompts": run.prompts.model_dump(exclude_none=True)} if run.prompts else {}),
        },
        model=getattr(generator, "id", "unknown"),
    )
