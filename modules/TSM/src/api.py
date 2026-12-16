"""api.py — FastAPI-сервис TSM (бриф §5).

Простые синхронные эндпоинты, минимум полей. Все вычисления — в памяти
процесса, фоновых задач нет: каждый вызов возвращает готовый результат.
Единственный побочный эффект — запись базовых метрик в `similarity_metrics`,
и только когда клиент явно передал пару publication_id + abstract_id.
"""

from __future__ import annotations

from typing import Literal

from fastapi import Body, FastAPI, HTTPException, Path

from . import calibration, db, service, validation
from .encoder_cache import STANDARD_ENCODERS, local_encoders, download_encoder, hub_dir
from .config import settings
from .profile import catalog, change_catalog, profile_revision, CalibrationProfile, ProfileError, list_profiles, load_profile
from .schemas import (
    CalibrateRequest,
    CalibrateResponse,
    DiagnoseFromMetricsRequest,
    DiagnoseRequest,
    DiagnoseResponse,
    ErrorResponse,
    HealthResponse,
    ProfileSummary,
    QComponents,
    RankingAnalyzeRequest,
    ValidationRequest,
)

TAGS_METADATA = [
    {"name": "service",
     "description": "Живость сервиса. Дешёвый вызов без обращения к моделям — "
                    "годится как liveness-проба оркестратора."},
    {"name": "diagnose",
     "description": "Диагноз пары «оригинал — реферат»: z-отклонения, класс "
                    "c1…c7 и метрика Q. Основной контракт, которым пользуется "
                    "KGS на каждой итерации."},
    {"name": "profiles",
     "description": "Калибровочные профили — μ/σ по трём осям, гиперпараметры "
                    "и метрическая конвенция. Профиль обязателен для любого "
                    "диагноза: без него z-отклонения не определены."},
    {"name": "calibrate",
     "description": "Построение профиля по парам «оригинал — авторский "
                    "реферат» из корпуса. Долгая операция (BERTScore по "
                    "корпусу), выполняется синхронно."},
    {"name": "validation",
     "description": "Статистика экспертной валидации метрики (§ 4.3.4): "
                    "согласие экспертов и согласованность метрики с их "
                    "суждением. Данные присылает Portal, TSM только считает."},
]

# Ошибки, общие для группы эндпоинтов. Раскрываются в `responses=` каждого
# маршрута, чтобы клиент видел в Swagger все коды, а не только 200 и 422.
ERR_PROFILE_404 = {
    404: {"model": ErrorResponse,
          "description": "Профиль с таким `profile_id` не найден в хранилище"}}
ERR_UNCALIBRATED_422 = {
    422: {"model": ErrorResponse,
          "description": "Профиль не откалиброван (нет μ/σ по осям), либо "
                         "нарушено ограничение на состав полей запроса"}}
ERR_BAD_REQUEST_400 = {
    400: {"model": ErrorResponse,
          "description": "Некорректные входные данные: нет DB_DSN для чтения "
                         "сохранённых метрик либо пустая выборка"}}

app = FastAPI(
    title="TSM — диагностическая оценка качества рефератов",
    version="0.5.3",
    summary="Метрика Q, классы c1…c7 и калибровка — единственный владелец "
            "математики оценки в AutoRefer",
    description=(
        "**Назначение.** Сервис принимает два текста (оригинал научной статьи "
        "и его реферат) и возвращает диагноз: вектор отклонений "
        "`z = (z_lex, z_sem, z_comp)`, диагностический класс `c1…c7` и "
        "интегральную метрику качества `Q ∈ (0, 1]`.\n\n"
        "**Как устроен расчёт.** Сначала считаются три базовые метрики по "
        "конвенции профиля (ROUGE-L precision по леммам, BERTScore-F1, "
        "коэффициент сжатия). Затем они нормализуются по калибровочному "
        "профилю в z-отклонения, приоритетное правило `κ(z)` даёт класс, а "
        "асимметричные ядра штрафа сводят z к `Q`. Вся математика — в одном "
        "модуле `q_kernel.py`; API и дашборд зовут только его.\n\n"
        "**Что нужно знать интегратору.**\n"
        "- Любой диагноз требует `profile_id` — идентификатор калибровочного "
        "профиля (`GET /profiles`).\n"
        "- `POST /diagnose` пишет базовые метрики в БД **только** если "
        "переданы оба идентификатора `publication_id` и `abstract_id`; иначе "
        "расчёт идёт в памяти и ничего не сохраняется.\n"
        "- Семантическая метрика (BERTScore) требует torch и нейросетевого "
        "энкодера: на CPU вызов занимает секунды, калибровка по корпусу — "
        "часы. Канонический энкодер — `ai-forever/ruRoberta-large`.\n"
        "- Сервис русскоязычный: метрика калибрована под русские тексты.\n\n"
        "**Ошибки.** Любой отказ возвращает JSON вида `{\"detail\": \"…\"}`. "
        "Коды: `404` — нет профиля, `422` — профиль не откалиброван или "
        "нарушен контракт полей, `400` — некорректная выборка или нет доступа "
        "к БД."
    ),
    openapi_tags=TAGS_METADATA,
    servers=[
        {"url": "/", "description": "Текущий хост (так открыт этот Swagger)"},
        {"url": "http://tsm:8020", "description": "Имя сервиса внутри сети docker compose"},
        {"url": "http://localhost:8020", "description": "Локальный запуск"},
    ],
)


def _load_or_404(profile_id: str) -> CalibrationProfile:
    try:
        return load_profile(settings.profiles_dir, profile_id)
    except ProfileError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/health", response_model=HealthResponse, tags=["service"],
         summary="Живость сервиса и число загруженных профилей",
         response_description="Сервис готов принимать запросы; показано, "
                              "сколько профилей видно и задан ли DB_DSN")
def health() -> HealthResponse:
    """Дешёвая проба без обращения к моделям и БД.

    `profiles_count` = 0 означает, что каталог профилей пуст — диагноз в таком
    состоянии невозможен, сначала нужна калибровка (`POST /calibrate`).
    `db: unset` — метрики никуда не пишутся, расчёт идёт только в памяти.
    """
    return HealthResponse(
        status="ok",
        profiles_count=len(list_profiles(settings.profiles_dir)),
        db="configured" if settings.db_dsn else "unset",
    )


@app.get("/profiles", response_model=list[ProfileSummary], tags=["profiles"],
         summary="Перечень калибровочных профилей",
         response_description="Краткие карточки профилей: идентификатор, "
                              "метка, дата, энкодер и размер корпуса")
def get_profiles() -> list[ProfileSummary]:
    """Список того, что можно подставить в `profile_id` любого диагноза.

    Энкодер в карточке важен для сопоставимости: профили, снятые разными
    энкодерами, несравнимы между собой, и при загрузке это проверяется.
    """
    summaries: list[ProfileSummary] = []
    state = profile_settings()
    default = state["default_profile"]
    for p in list_profiles(settings.profiles_dir):
        summaries.append(ProfileSummary(
            test_ids=p.meta.parameters.get("split", {}).get("test_ids"),
            profile_revision=profile_revision(p),
            profile_id=p.profile_id, is_default=p.profile_id == default, configured_encoder=state["configured_encoder"],
            label=p.label,
            created_at=p.created_at,
            encoder=p.metric_convention.encoder,
            encoder_local=p.metric_convention.encoder in state["local_encoders"],
            corpus_size=p.meta.corpus_size,
        ))
    return sorted(summaries, key=lambda p: not p.is_default)


@app.get("/profile-settings", tags=["profiles"])
def profile_settings():
    state = catalog(settings.profiles_dir, settings.encoder)
    local = local_encoders()
    return {**state, "local_encoders": sorted(local),
            "missing_encoders": sorted((STANDARD_ENCODERS | set(state["encoders"])) - local)}


@app.post("/profile-settings", tags=["profiles"])
def edit_profile_settings(action: Literal["default", "default_encoder", "delete_profile", "add_encoder", "remove_encoder"], value: str):
    try:
        change_catalog(settings.profiles_dir, settings.encoder, action, value)
        return profile_settings()
    except ProfileError as exc:
        raise HTTPException(400, detail=str(exc)) from exc


@app.get("/profiles/{profile_id}", tags=["profiles"],
         summary="Полный калибровочный профиль",
         response_description="Профиль целиком: μ/σ по трём осям, "
                              "гиперпараметры h/β/α, пороги q_thr и границы ν, "
                              "метрическая конвенция и метаданные калибровки",
         responses={**ERR_PROFILE_404})
def get_profile(profile_id: str = Path(
        description="Идентификатор профиля из `GET /profiles`",
        examples=["calib-480-v15-rRl"])):
    """Всё содержимое профиля — для воспроизводимости расчёта на стороне клиента.

    Метрическая конвенция (вид ROUGE, единицы сжатия, флаг лемматизации, имя
    энкодера) — обязательная часть профиля: именно она фиксирует, какими
    измерениями получены μ/σ, и проверяется при загрузке.
    """
    try:
        return load_profile(settings.profiles_dir, profile_id)
    except ProfileError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/diagnose", response_model=DiagnoseResponse, tags=["diagnose"],
          summary="Диагноз пары «оригинал — реферат» по двум текстам",
          response_description="Диагноз: z по трём осям, класс c1…c7, метрика "
                               "Q, покомпонентные вклады и сырые метрики",
          responses={**ERR_PROFILE_404, **ERR_UNCALIBRATED_422})
def diagnose(req: DiagnoseRequest) -> DiagnoseResponse:
    """Основной контракт сервиса: два текста + профиль → диагноз.

    Сервис сам считает три базовые метрики (ROUGE-L precision, BERTScore-F1,
    сжатие), нормализует их профилем и классифицирует. Клиенту не нужно ничего
    знать про ROUGE и BERTScore — он присылает тексты и получает класс и Q.

    **Целевая длина.** Необязательное `target_words` задаёт, к какой длине
    реферат стремился: ось сжатия считается относительно неё, а не «стиля
    авторов» корпуса. Для символов цель оценивается по средней длине слова
    с разделителями в оригинале. Без цели берётся корпусное среднее из профиля.

    **Запись в БД.** `publication_id` и `abstract_id` передаются **только
    вместе**: тогда базовые метрики пишутся в `similarity_metrics`. Передать
    ровно один из них — ошибка 422. Без них расчёт идёт в памяти и в ответе
    возвращается поле `metrics`.
    """
    # Persistence — только когда переданы ОБА идентификатора (решение Ф0).
    if (req.publication_id is None) != (req.abstract_id is None):
        raise HTTPException(
            status_code=422,
            detail="publication_id и abstract_id должны быть заданы вместе "
                   "(или оба отсутствовать).",
        )
    profile = _load_or_404(req.profile_id)
    revision = profile_revision(profile)
    if req.expected_encoder and req.expected_encoder != profile.metric_convention.encoder:
        raise HTTPException(409, detail=f"Запрошен {req.expected_encoder}, энкодер профиля {profile.metric_convention.encoder}")
    if req.expected_revision and req.expected_revision != revision:
        raise HTTPException(409, detail="Профиль изменился после начала прогона")
    try:
        metrics, z, cls, q, components = service.diagnose_texts(
            profile, req.original_text, req.summary_text,
            target_words=req.target_words)
    except (service.ProfileNotCalibrated, service.InvalidLength) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if req.publication_id is not None and req.abstract_id is not None:
        writer = db.get_writer()
        if writer is not None:
            writer.write_base_metrics(
                req.publication_id, req.abstract_id, metrics,
                comparison_type=db.COMPARISON_DIAGNOSIS,
                compression_unit=profile.metric_convention.compression_unit,
            )
    return DiagnoseResponse(profile_id=profile.profile_id, encoder=profile.metric_convention.encoder,
                            profile_revision=revision, z=z, diag_class=cls, q=q, metrics=metrics,
                            components=QComponents(**components))


@app.post("/diagnose/from-metrics", response_model=DiagnoseResponse,
          tags=["diagnose"],
          summary="Диагноз по уже посчитанным базовым метрикам",
          response_description="Диагноз без поля `metrics`: z, класс, Q и "
                               "покомпонентные вклады",
          responses={**ERR_PROFILE_404, **ERR_UNCALIBRATED_422})
def diagnose_from_metrics(req: DiagnoseFromMetricsRequest) -> DiagnoseResponse:
    """Быстрый путь: тексты не передаются, BERTScore не считается.

    Нужен, когда базовые метрики уже посчитаны и сохранены (пересчёт классов
    при другом α, повторный анализ, массовая переоценка корпуса). Значения
    `s_lex`, `s_sem`, `s_comp` должны быть получены той же метрической
    конвенцией, что записана в профиле, иначе нормализация бессмысленна.
    """
    profile = _load_or_404(req.profile_id)
    try:
        z, cls, q, components = service.diagnose_from_metrics(
            profile, req.s_lex, req.s_sem, req.s_comp,
            mu_comp_override=req.target_comp_mean)
    except service.ProfileNotCalibrated as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return DiagnoseResponse(z=z, diag_class=cls, q=q, metrics=None,
                            components=QComponents(**components))


def _auto_for_abstracts(profile, abstract_ids: list[int]) -> tuple[dict, int]:
    """Автоматические оценки по рефератам: {abstract_id: {Q,…,ROUGE-L,BERTScore}}.

    Метрики берутся из `similarity_metrics` (повторный BERTScore не нужен) и
    нормализуются профилем. Рефераты без всех трёх сохранённых метрик
    пропускаются (второе значение кортежа — их число).
    """
    stored = db.read_metrics_for_abstracts(settings.db_dsn, abstract_ids)
    result, skipped = {}, 0
    for abstract_id in abstract_ids:
        metrics = stored.get(abstract_id) or {}
        s_lex = metrics.get(settings.metric_name_lex)
        s_sem = metrics.get(settings.metric_name_sem)
        s_comp = metrics.get(f"compression_ratio_{profile.metric_convention.compression_unit}")
        if None in (s_lex, s_sem, s_comp):
            skipped += 1
            continue
        _z, _cls, q, components = service.diagnose_from_metrics(
            profile, s_lex, s_sem, s_comp)
        result[abstract_id] = {"Q": q, **components,
                               "ROUGE-L": s_lex, "BERTScore": s_sem}
    return result, skipped


@app.post("/validation/analyze-ranking", tags=["validation"],
          summary="Ранжирование: согласие экспертов (W) и согласованность порядка",
          response_description="Согласие экспертов (W Кендалла), ранговая "
                               "корреляция и попарная точность порядка метрик "
                               "против консенсуса, бутстрэп-ДИ и примечания",
          responses={**ERR_PROFILE_404, **ERR_UNCALIBRATED_422,
                     **ERR_BAD_REQUEST_400})
def validation_analyze_ranking(req: RankingAnalyzeRequest) -> dict:
    """Насколько метрика воспроизводит экспертный порядок рефератов (§ 4.3.4).

    Автоматические оценки кандидатов TSM считает сам из сохранённых метрик +
    профиль. Кандидаты без метрик исключаются из своего документа.
    """
    profile = _load_or_404(req.profile_id)
    all_ids = [c.abstract_id for d in req.documents for c in d.candidates]
    try:
        auto_by_abstract, skipped = _auto_for_abstracts(profile, all_ids)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except service.ProfileNotCalibrated as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    documents = []
    for doc in req.documents:
        cands = [{"cand_id": c.cand_id,
                  "auto": auto_by_abstract.get(c.abstract_id) or {}}
                 for c in doc.candidates]
        documents.append({
            "item_id": doc.item_id, "candidates": cands,
            "rankings": [r.model_dump() for r in doc.rankings]})

    result = validation.ranking_analyze(
        documents, method=req.method, n_boot=req.bootstrap, seed=req.seed)
    result["profile_id"] = req.profile_id
    result["candidates_without_metrics"] = skipped
    if skipped:
        result["notes"].append(
            f"У {skipped} рефератов нет сохранённых метрик — они исключены "
            "из своих наборов.")
    return result


@app.post("/validation/analyze", tags=["validation"],
          summary="Экспертная валидация: согласие экспертов и согласованность метрик",
          response_description="Три таблицы § 4.3.4: согласие экспертов "
                               "(α Криппендорфа, ICC), согласованность метрик "
                               "(ρ Спирмена с бутстрэп-ДИ, поправка "
                               "Бенджамини–Хохберга, тест Уильямса) и "
                               "«класс × названный недостаток»",
          responses={**ERR_PROFILE_404, **ERR_UNCALIBRATED_422,
                     **ERR_BAD_REQUEST_400})
def validation_analyze(req: ValidationRequest) -> dict:
    """Три таблицы § 4.3.4 по присланной выборке и экспертным оценкам.

    Автоматические оценки TSM собирает сам: берёт сохранённые базовые метрики
    из `similarity_metrics` и нормализует их профилем — повторно считать
    BERTScore не нужно. Позиции без сохранённых метрик в корреляции не входят
    (их число видно в поле `n` каждой ячейки).
    """
    profile = _load_or_404(req.profile_id)
    try:
        auto_by_abstract, skipped = _auto_for_abstracts(
            profile, [i.abstract_id for i in req.items])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except service.ProfileNotCalibrated as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    items = [{"item_id": item.item_id, "role": item.role,
              "class": item.diag_class,
              "auto": auto_by_abstract.get(item.abstract_id) or {}}
             for item in req.items]

    experts = req.experts or sorted({r.expert for r in req.ratings})
    result = validation.analyze(
        items, [r.model_dump() for r in req.ratings], experts, req.defect_map,
        scope=req.scope, method=req.method, vote=req.vote,
        n_boot=req.bootstrap, seed=req.seed)
    result["profile_id"] = req.profile_id
    result["items_without_metrics"] = skipped
    if skipped:
        result["notes"].append(
            f"У {skipped} позиций нет сохранённых метрик — они исключены из "
            "корреляций (прогоните диагностику для этих рефератов).")
    return result


@app.post("/calibrate", response_model=CalibrateResponse, tags=["calibrate"],
          summary="Построить калибровочный профиль по корпусу",
          response_description="Идентификатор нового профиля, размер корпуса "
                               "после отбраковки выбросов, метод оценки и "
                               "p-значения проверки нормальности по осям",
          responses={**ERR_BAD_REQUEST_400})
def calibrate_endpoint(req: CalibrateRequest) -> CalibrateResponse:
    """Снимает эталонное распределение по парам «оригинал — авторский реферат».

    Из БД берутся публикации по фильтру `source`/`tag`, для каждой считаются
    три базовые метрики против авторского реферата, отбрасываются выбросы по
    правилу 3σ, оцениваются μ/σ (k-fold при `kfold ≥ 2`) и решаются пороги ν
    из перцентиля α. Результат сохраняется файлом в каталог профилей и сразу
    доступен в `GET /profiles`.

    **Долгая операция.** Выполняется синхронно и по корпусу в сотни документов
    занимает минуты на GPU и часы на CPU — поднимайте таймаут клиента
    (в портале это `PORTAL_TSM_TIMEOUT_S`, по умолчанию 7200 с).
    """
    try:
        profile = calibration.calibrate(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    from hashlib import sha256
    from .profile import profile_path
    return CalibrateResponse(
        split=profile.meta.parameters.get("split"),
        profile_sha256=sha256(profile_path(settings.profiles_dir, profile.profile_id).read_bytes()).hexdigest(),
        profile_id=profile.profile_id,
        corpus_size=profile.meta.corpus_size or 0,
        outliers_removed=int(profile.meta.outliers.get("count", 0)),
        method=profile.meta.method or "plain",
        normality_p=profile.meta.normality_p,
    )


@app.get("/model-storage", tags=["profiles"])
def encoder_storage():
    state = profile_settings()
    return {"installed": state["local_encoders"], "suggestions": state["missing_encoders"],
            "default": state["configured_encoder"]}


@app.post("/model-storage", tags=["profiles"])
def change_encoder(action: Literal["download", "delete"] = Body(),
                   name: str = Body(max_length=193, pattern=r"^[\w-][\w.-]*(/[\w-][\w.-]*)?$")):
    import shutil
    from . import metrics

    if "--" in name or ".." in name or name.endswith("."):
        raise HTTPException(422, "Некорректное имя репозитория")
    repo = hub_dir() / ("models--" + name.replace("/", "--"))
    if repo.is_symlink():
        raise HTTPException(409, "Каталог модели является символической ссылкой")
    if action == "delete":
        with metrics._SCORER_LOCK:
            if name not in local_encoders():
                raise HTTPException(404, "Энкодер отсутствует в кэше")
            try:
                shutil.rmtree(repo)
            except OSError as exc:
                raise HTTPException(500, "Не удалось удалить каталог энкодера") from exc
            for key in list(metrics._SCORER_CACHE):
                if key[0] == name:
                    del metrics._SCORER_CACHE[key]
    else:
        try:
            download_encoder(name)
        except ImportError as exc:
            raise HTTPException(503, "Соберите TSM с поддержкой BERTScore") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(502, "Не удалось скачать энкодер. Проверьте имя, доступ к Hugging Face и место на диске.") from exc
    return {"ok": True}
