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

from .accounting import GenerationError, Ledger, accounting, digest
from .engine import Cycle, Decision
from .selection import in_target
from .generator import _RetryingGenerator

from .tsm_client import ProfileConflict, TSMError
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


def summary_cycle(generator, tsm_client, run, settings, ledger):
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

    def request(state, previous):
        draft = previous.summary_text if previous is not None else None
        opts = dict(lang=lang, aspect=run.aspect, prompts=run.prompts)
        if run.revise and draft is not None:
            messages = build_revise_prompt(state, run.original_text, keywords, draft, **opts)
        else:
            messages = build_prompt(state, run.original_text, keywords, **opts)
        return messages, _decoding_for(state, run.think, run.num_ctx, lang, settings)

    def effective(request):
        messages, dec = request
        # target_words itself is not sent by real backends, only token limits.
        if isinstance(generator, _RetryingGenerator):
            limits = generator._resolve_length(dec)
            return messages, dec["temperature"], limits if ledger.backend == "transformers" else limits[0]
        return messages, dec

    def generate(t, request):
        ledger.iteration = t
        ledger.reason = "feedback" if t else "initial"
        return generator.generate(*request)

    def evaluate(t, theta, summary, gen_s, trajectory):
        if not diagnose:
            return IterationRecord(iteration=t, theta=theta, summary_text=summary,
                                   seconds=gen_s, gen_seconds=gen_s, action="single_pass")

        # На ось сжатия передаём ИСХОДНУЮ цель оператора (θ₀), а не «уплывшую»
        # политикой theta.target_words: генерацию политика раздувает намеренно,
        # но оценка должна оставаться относительно запрошенной длины.
        _t = perf_counter()
        expected = {}
        if run.expected_encoder:
            expected["expected_encoder"] = run.expected_encoder
        if run.expected_revision:
            expected["expected_revision"] = run.expected_revision
        if trajectory and trajectory[0].profile_revision:
            expected["expected_revision"] = trajectory[0].profile_revision
        with ledger.service("tsm/diagnose"):
            diag = tsm_client.diagnose(run.original_text, summary, run.profile_id,
                                       target_words=eval_target_words, **expected)
            if ((run.expected_revision and diag.profile_revision != run.expected_revision)
                    or (run.expected_encoder and diag.encoder != run.expected_encoder)
                    or (trajectory and (diag.profile_revision != trajectory[0].profile_revision
                                        or diag.encoder != trajectory[0].encoder))):
                raise ProfileConflict(
                    f"Несовместимый профиль {run.profile_id}. Ожидались ревизия "
                    f"{expected.get('expected_revision')} и энкодер "
                    f"{run.expected_encoder or (trajectory[0].encoder if trajectory else None)}, "
                    f"получены {diag.profile_revision} и {diag.encoder}")
            if (diag.q is None or not math.isfinite(diag.q) or not 0 <= diag.q <= 1
                    or diag.diag_class not in ("c1", "c2", "c3", "c4", "c5", "c6", "c7")
                    or diag.z is None or not all(map(math.isfinite, diag.z.model_dump().values()))):
                raise TSMError("Некорректный диагноз TSM")
        if not trajectory:
            ledger.revision = diag.profile_revision
            for row in ledger.attempts:
                row["profile_revision"] = ledger.revision
        diag_s = perf_counter() - _t

        return IterationRecord(
            iteration=t, theta=theta, summary_text=summary,
            profile_id=run.profile_id, encoder=diag.encoder,
            profile_revision=diag.profile_revision, metrics=diag.metrics,
            z=diag.z, diag_class=diag.diag_class, q=diag.q,
            seconds=gen_s + diag_s, gen_seconds=gen_s, diag_seconds=diag_s,
        )

    def signal(records, terminal):
        last = records[-1]
        if not diagnose:
            return STOP_SINGLE_PASS
        if in_target(last):
            return STOP_TARGET
        if settings.q_early_stop is not None and last.q >= settings.q_early_stop:
            return STOP_Q_EARLY
        if terminal or last.iteration >= t_max - 1:
            return STOP_T_MAX
        window = settings.stagnation_window
        if len(records) > window:
            recent = max(r.q for r in records)
            older = max(r.q for r in records[:-window])
            if recent - older < settings.stagnation_eps:
                return STOP_STAGNATION
        return None

    def policy(records):
        last = records[-1]
        history = [r.diag_class for r in records[:-1]]
        new = apply_policy(last.theta, last.diag_class, last.z, history, settings=settings)
        return Decision(new, _describe_action(last.theta, new, last.diag_class))

    return Cycle(request, generate, evaluate, signal, policy, in_target, effective)


def _execute(generator, tsm_client, run, settings, ledger, trajectory):
    cycle = summary_cycle(generator, tsm_client, run, settings, ledger)
    diagnose = run.diagnose
    lang = run.lang
    t_max = run.t_max if run.use_feedback and diagnose else 1
    eval_target_words = run.operator_target_words or run.theta0.target_words
    stop_reason = cycle.run(run.theta0, t_max, trajectory).reason
    best = cycle.select(trajectory, "R0") if diagnose else trajectory[0]
    selected = cycle.select(trajectory, run.selection_strategy) if diagnose else best
    # Без диагноза (lang=en) Q* и «достигнута цель» не определены.
    reached = (trajectory[-1].diag_class == "c1") if diagnose else None

    return IterateResponse(
        best_summary=best.summary_text,
        best_q=best.q, best_iteration=best.iteration,
        selected_summary=selected.summary_text, selected_iteration=selected.iteration,
        selected_q=selected.q, selected_class=selected.diag_class,
        last_class=trajectory[-1].diag_class,
        ever_reached_target=any(cycle.admissible(r) for r in trajectory) if diagnose else None,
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
