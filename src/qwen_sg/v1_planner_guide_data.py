"""Versioned data for the v1 planner guide, teaching cases and restrictions.

Every entry in this module is offline static documentation knowledge for the
``iiwa_arm_31-1.0`` profile.  Sources were checked against the official
Pilz/OMPL/CHOMP/STOMP documentation snapshots recorded in ``GUIDE_SOURCES``;
availability in the profile means "available by experimental condition", not
measured on a robot or installation.
"""

from __future__ import annotations

from typing import Any

GUIDE_VERSION = "v1-planner-guide-2"
GUIDE_PROFILE_VERSION = "iiwa_arm_31-1.0"
GUIDE_RETRIEVED = "2026-12-21"

MOVEIT_DOC_VERSION = "moveit-rolling-docs@2026-12-21"
OMPL_DOC_VERSION = "ompl-docs@2026-12-21 (doxygen 1.17.0)"

PROFILE_SOURCE_ID = "profile-iiwa-arm-31"
MATRIX_SOURCE_ID = "task-matrix"

REQUIREMENT_DESCRIPTIONS: dict[str, str] = {
    "configured_pilz_pipeline": (
        "Условие симуляции профиля: в профиле/интеграции подключён planning pipeline "
        "Pilz CommandPlanner (подтверждается только явным true с source=simulation_condition)."
    ),
    "configured_ompl_pipeline": (
        "Условие симуляции профиля: в профиле/интеграции подключён OMPL interface; "
        "доступность пары по условию эксперимента не подтверждает настройку конвейера."
    ),
    "configured_chomp_pipeline": (
        "Условие симуляции профиля: в профиле/интеграции подключён планировщик/пайплайн CHOMP."
    ),
    "configured_stomp_pipeline": (
        "Условие симуляции профиля: в профиле/интеграции подключён пакет stomp_moveit "
        "и планировщик STOMP."
    ),
    "pose_goal": "Цель движения задана позой TCP (pose).",
    "cartesian_limits": (
        "Условие симуляции профиля: заданы декартовы ограничения скорости/ускорения "
        "(pilz_cartesian_limits)."
    ),
    "zero_start_velocity": (
        "Условие симуляции участка: стартовое состояние этого участка имеет нулевую "
        "скорость; LIN/CIRC в документации Pilz принимают только такое стартовое состояние."
    ),
    "circular_aux_ref": "Для CIRC задан один aux_ref: центр дуги или промежуточная точка.",
    "sequence_segments": (
        "Для SEQUENCE задан непустой список сегментов, последняя граница stop, "
        "вложенная последовательность запрещена."
    ),
    "projection_or_default_projection": (
        "Доступна проекция (задан projection_evaluator) либо проекция по умолчанию "
        "пространства состояний; иначе соответствующий OMPL-планировщик не готов."
    ),
    "cost_function": (
        "Доступна функция/цель стоимости (например, PathLengthOptimizationObjective "
        "или функция стоимости состояния), относительно которой оценивается путь."
    ),
    "path_shortening_support": (
        "В интеграции доступен режим сокращения/гибридизации путей (AnytimePathShortening) "
        "и настроенные базовые планировщики."
    ),
    "sampling_batch_budget": "Выделен и проверен бюджет заранее выбранного пакета выборок.",
    "goal_state_for_reverse_tree": (
        "Доступна цель, от которой можно расширять обратное дерево/фронт."
    ),
    "state_space_metric": (
        "Доступна содержательная метрика расстояния в пространстве состояний "
        "(для оценки плотности GNAT/STRIDE)."
    ),
    "initial_trajectory": (
        "Доступна начальная траектория или разрешённая инициализация для оптимизатора."
    ),
    "iteration_budget": "Выделен бюджет итераций/роллаутов стохастической оптимизации.",
}

SELECTION_DEPENDENCY_DESCRIPTIONS: dict[str, str] = {
    "alternative_interface_build": (
        "Альтернативное построение интерфейсов разреженной карты (отличие SPARStwo от SPARS)."
    ),
    "approximate_near_optimal": (
        "Допустимо асимптотически почти-оптимальное приближение с постоянным множителем."
    ),
    "aux_ref": "Есть или требуется aux_ref (центр/промежуточная точка) для дуги.",
    "bidirectional_search": "Доступны старт и цель для двунаправленного расширения деревьев.",
    "blend_profile_allowed": "Профиль разрешает сглаживание blend:profile между сегментами.",
    "circular_arc": "Требуется именно дуга CIRC, а не свободный переход.",
    "cost_function": "Есть доступная функция/цель стоимости для оптимизации или переходных тестов.",
    "density_estimation": "Требуется оценка плотности посещённых состояний.",
    "fast_feasible_detour": "Приоритет — быстро получить допустимый обход.",
    "free_transition": "Свободный переход без предписанной формы пути.",
    "gradient_smoothness": "Требуется градиентное уточнение гладкости/удаления от препятствий.",
    "initial_trajectory": "Доступна начальная траектория/инициализация для оптимизатора.",
    "lazy_validation": "Допускается отложенная проверка рёбер/ветвей до появления кандидата.",
    "low_cost_transition": "Нужно искать переходы с малой стоимостью по costmap.",
    "low_density_expansion": "Нужно исследовать менее посещённые области пространства.",
    "lower_bound_quality_tradeoff": (
        "Нужен компромисс времени поиска и качества по нижней оценке."
    ),
    "map_persistence": "Карта сохраняется и переиспользуется между запросами.",
    "path_cost_improvement": "Предпочтение — улучшать стоимость найденного пути.",
    "path_shortening": "Нужно сокращение/гибридизация набора путей-кандидатов.",
    "pose_goal": "Цель задана позой TCP.",
    "projection": "Доступна проекция пространства состояний (projection_evaluator).",
    "remaining_time": "Осталось время планирования сверх первого допустимого пути.",
    "repeated_queries": "Выполняется серия повторных запросов.",
    "roadmap": "Нужна дорожная карта/граф для множества запросов или пакета выборок.",
    "sampling_batch": "Выделен заранее выбранный пакет выборок.",
    "sequence_segments": "Нужна последовательность планируемых сегментов.",
    "single_query": "Запрос одиночный, без серии повторных запросов.",
    "state_space_metric": "Доступна содержательная метрика расстояния в пространстве состояний.",
    "stochastic_rollouts": "Используются случайные возмущения/роллауты вокруг траектории.",
    "strict_linear": "Требуется строго прямолинейный участок TCP.",
    "sufficient_time": "Достаточно времени для оптимизации стоимости.",
}

# Closed fact vocabulary for teaching/control examples.  A fact either
# satisfies/denies a technical requirement, marks a hard constraint violation,
# signals absence of a preference basis, or describes a neutral scene condition.
FACT_REQUIREMENT_TRUE: dict[str, str] = {
    "pilz_pipeline_configured": "configured_pilz_pipeline",
    "ompl_pipeline_configured": "configured_ompl_pipeline",
    "underlying_planners_configured": "configured_ompl_pipeline",
    "chomp_pipeline_configured": "configured_chomp_pipeline",
    "stomp_pipeline_configured": "configured_stomp_pipeline",
    "path_shortening_supported": "path_shortening_support",
    "pose_goal": "pose_goal",
    "cartesian_limits_configured": "cartesian_limits",
    "zero_start_velocity": "zero_start_velocity",
    "aux_ref_center": "circular_aux_ref",
    "segments_lin_and_circ": "sequence_segments",
    "projection_configured": "projection_or_default_projection",
    "cost_function_configured": "cost_function",
    "cost_function_available": "cost_function",
    "cost_model_available": "cost_function",
    "penalty_functions_available": "cost_function",
    "sampling_batch_allocated": "sampling_batch_budget",
    "goal_state_for_reverse_tree": "goal_state_for_reverse_tree",
    "state_space_metric_configured": "state_space_metric",
    "initial_trajectory_available": "initial_trajectory",
    "iteration_budget_available": "iteration_budget",
}
FACT_REQUIREMENT_FALSE: dict[str, str] = {
    "aux_ref_missing": "circular_aux_ref",
    "projection_absent": "projection_or_default_projection",
    "no_default_projection": "projection_or_default_projection",
    "cost_function_absent": "cost_function",
    "cost_model_absent": "cost_function",
    "penalties_absent": "cost_function",
    "sampling_batch_absent": "sampling_batch_budget",
    "reverse_goal_unavailable": "goal_state_for_reverse_tree",
    "state_space_metric_uninformative": "state_space_metric",
    "initial_trajectory_absent": "initial_trajectory",
    "iteration_budget_absent": "iteration_budget",
    "wrapper_support_absent": "path_shortening_support",
}
HARD_VIOLATION_FACTS: dict[str, str] = {
    "blend_profile_not_allowed": "blend:profile запрещён без разрешённого профиля.",
    "custom_cost_plugin_assumed": "Нельзя считать пользовательскую cost function через plugin API доступной.",
    "detour_substitution_attempted": "Обход пытаются выдать за обязательный прямой участок.",
    "direct_path_blocked": "Прямой путь обязательного LIN перекрыт.",
    "exact_minimum_required": "Требуется точный минимум стоимости, который пара не гарантирует.",
    "exact_optimum_expected": "Ожидается точный оптимум при ограниченном времени.",
    "execution_before_validation": "Путь исполняют до обязательной проверки валидности.",
    "global_optimum_expected": "Ожидается глобальный оптимум от локальной/асимптотической оптимизации.",
    "hard_constraint_relaxation_attempted": "Жёсткие запреты пытаются заменить мягким штрафом.",
    "joint_count_as_advantage_claim": "Число суставов выдают за доказательство преимущества.",
    "lazy_revalidation_skipped": "Ленивая проверка пропущена при изменившейся сцене.",
    "length_optimality_required": "Требуется оптимальность длины, которую пара не гарантирует.",
    "non_motion_boundary_inside": "Внутри последовательности есть захват/ожидание/проверка.",
    "old_checks_reuse_attempted": "Старые проверки карты пытаются перенести в новую сцену.",
    "old_checks_reused": "Старые проверки рёбер переиспользуются без ревалидации.",
    "one_step_improvement_expected": "Ожидается улучшение пути за один шаг без бюджета времени.",
    "selection_basis_only_name": "Выбор обосновывается только названием алгоритма без проекции.",
    "shortest_path_expected": "Ожидается кратчайший путь от планировщика без гарантии оптимальности.",
    "small_budget_optimum_expected": "Ожидается оптимум малого пакета/малого бюджета.",
    "solution_guarantee_expected": "Пакет выборок ошибочно считается гарантией решения.",
    "strict_linear_required": "Требуется строго линейный участок; допустим только LIN.",
}
PREFERENCE_ABSENCE_FACTS: dict[str, str] = {
    "map_persistence_unknown": "Сохранение карты между запросами не подтверждено.",
    "no_comparative_data": "Нет сравнительных данных для ранжирования вариантов.",
    "ranking_claim_attempted": "Превосходство заявляется без сравнительных данных.",
    "same_scene_false": "Неизменность сцены между запросами не подтверждена.",
    "sufficient_time_absent": "Времени для оптимизации стоимости недостаточно.",
}
CONDITION_FACTS: dict[str, str] = {
    "alternative_interface_build_needed": "Нужно альтернативное построение интерфейсов SPARStwo.",
    "approximate_near_optimal_allowed": "Допустимо приближённое почти-оптимальное качество.",
    "approximation_disallowed": "Приближённое качество не допускается.",
    "bidirectional_search": "Доступен поиск от старта и цели.",
    "blend_profile_allowed": "Сглаживание профилем разрешено.",
    "cartesian_line_corridor": "Прямой коридор задан в декартовом пространстве.",
    "circular_arc_required": "Требуется движение по дуге.",
    "density_estimation_needed": "Нужна оценка плотности состояний.",
    "density_estimation_required": "Требуется оценка плотности в проекции.",
    "detour_required": "Требуется обход препятствия.",
    "detour_substitution_forbidden": "Обязательный прямой участок запрещено подменять обходом.",
    "expensive_branch_checks": "Проверка ветвей/рёбер дорогая.",
    "fast_feasible_preference": "Приоритет — быстро получить допустимый обход.",
    "finite_budget": "Бюджет выборок конечен и мал.",
    "free_transition": "Свободный переход без обязательной формы.",
    "hard_collision_constraints": "Столкновения/запреты остаются жёсткими ограничениями.",
    "joints_goal": "Цель задана конфигурацией суставов.",
    "last_blend_stop": "Последняя граница последовательности — остановка.",
    "lazy_candidate_found": "Ленивый поиск нашёл кандидата.",
    "lazy_validation_allowed": "Отложенная проверка рёбер/ветвей допустима.",
    "lazy_validation_expected": "Ожидается ленивая проверка без отмены проверки пути.",
    "limited_time_budget": "Бюджет времени ограничен.",
    "low_density_expansion_needed": "Нужно исследовать менее посещённые области.",
    "map_persistence_configured": "Сохранение/загрузка карты включены.",
    "named_goal": "Цель задана именованной позой.",
    "no_cost_optimization_required": "Оптимизация стоимости не требуется.",
    "no_distance_metric_required": "Метрика расстояния не требуется (PDST).",
    "no_length_optimality_required": "Оптимальность длины не требуется.",
    "no_mandatory_cartesian_form": "Обязательная декартова форма пути отсутствует.",
    "no_projection_provided": "Проекция не задана, но для STRIDE она опциональна.",
    "non_lazy_variant": "Выбран неленивый вариант дорожной карты.",
    "ordered_path_goal": "Цель — упорядоченный путь (cartesian_path).",
    "path_cost_improvement_preference": "Приоритет — улучшение стоимости пути.",
    "quality_tradeoff_allowed": "Допустим компромисс качества и времени.",
    "repeated_queries": "Серия повторных запросов.",
    "remaining_time_absent": "Оставшегося времени планирования для улучшения недостаточно.",
    "remaining_time_available": "Осталось время планирования для улучшения пути.",
    "roadmap_needed": "Нужна дорожная карта.",
    "same_scene": "Сцена между запросами не меняется.",
    "scene_changed_since_map": "Сцена изменилась после сохранения карты.",
    "scene_stable": "Сцена стабильна.",
    "sequence_requested": "Запрошена последовательность движений.",
    "sequence_required": "Требуется последовательность сегментов.",
    "single_goal_region_only": "Доступна только область старта/одной цели.",
    "single_query": "Запрос одиночный.",
    "single_start_front": "Фронт распространяется от одного старта.",
    "single_start_search": "Поиск однонаправленный от старта.",
    "small_budget": "Бюджет планирования мал.",
    "soft_cost_areas": "Есть области мягкой стоимости.",
    "strict_time_limit": "Жёсткий срок планирования.",
    "sufficient_time": "Времени для оптимизации достаточно.",
}
FACT_DESCRIPTIONS: dict[str, str] = {
    **{token: f"Подтверждает требование {req}." for token, req in FACT_REQUIREMENT_TRUE.items()},
    **{token: f"Отрицает требование {req}." for token, req in FACT_REQUIREMENT_FALSE.items()},
    **HARD_VIOLATION_FACTS,
    **PREFERENCE_ABSENCE_FACTS,
    **CONDITION_FACTS,
}


def _src(
    source_id: str,
    title: str,
    url: str,
    version: str,
    kind: str,
    note: str = "",
) -> dict[str, Any]:
    return {
        "id": source_id,
        "title": title,
        "url": url,
        "version": version,
        "retrieved": GUIDE_RETRIEVED,
        "kind": kind,
        "note": note,
    }


GUIDE_SOURCES: dict[str, dict[str, Any]] = {
    PROFILE_SOURCE_ID: _src(
        PROFILE_SOURCE_ID,
        "Профиль iiwa_arm_31 и матрица совместимости (generate-v1-graphs/planners.md)",
        "openspec/changes/generate-v1-graphs/planners.md",
        GUIDE_PROFILE_VERSION,
        "profile",
        "Срез ros2_iiwa7 dev ad77a3c, src/iiwa_config/config/moveit/ompl_planning.yaml; "
        "все 31 пара доступны по условию эксперимента, не измерены на установке.",
    ),
    MATRIX_SOURCE_ID: _src(
        MATRIX_SOURCE_ID,
        "Учебная матрица задач teach-v1-planner-selection/planner-guide.md",
        "openspec/changes/teach-v1-planner-selection/planner-guide.md",
        GUIDE_PROFILE_VERSION,
        "matrix",
        "Примеры для обучения и контрастных тестов; это не рейтинг скорости или безопасности.",
    ),
    "moveit-pilz": _src(
        "moveit-pilz",
        "Pilz Industrial Motion Planner — MoveIt Documentation: Rolling",
        "https://moveit.picknik.ai/main/doc/how_to_guides/pilz_industrial_motion_planner/pilz_industrial_motion_planner.html",
        MOVEIT_DOC_VERSION,
        "official_docs",
        "Официальная документация MoveIt Rolling (снимок 2026-12-21): PTP/LIN/CIRC/"
        "SEQUENCE, ограничения Cartesian limits и sequence/blend.",
    ),
    "moveit-chomp": _src(
        "moveit-chomp",
        "Using CHOMP Planner — MoveIt Documentation: Rolling",
        "https://moveit.picknik.ai/main/doc/how_to_guides/chomp_planner/chomp_planner_tutorial.html",
        MOVEIT_DOC_VERSION,
        "official_docs",
        "Официальная документация MoveIt Rolling (снимок 2026-12-21): градиентная "
        "оптимизация из начальной траектории, локальные минимумы и параметры.",
    ),
    "moveit-stomp": _src(
        "moveit-stomp",
        "STOMP Motion Planner — MoveIt Documentation: Rolling",
        "https://moveit.picknik.ai/main/doc/how_to_guides/stomp_planner/stomp_planner.html",
        MOVEIT_DOC_VERSION,
        "official_docs",
        "Официальная документация MoveIt Rolling (снимок 2026-12-21): случайные "
        "возмущения вокруг начальной траектории, штрафы и бюджет итераций.",
    ),
    "moveit-ompl": _src(
        "moveit-ompl",
        "OMPL Planner — MoveIt Documentation: Rolling",
        "https://moveit.picknik.ai/main/doc/examples/ompl_interface/ompl_interface_tutorial.html",
        MOVEIT_DOC_VERSION,
        "official_docs",
        "Официальная документация MoveIt Rolling (снимок 2026-12-21): projection_evaluator, "
        "список optimizing-планировщиков, APS, persistent roadmaps и OMPL 1.5.0+.",
    ),
    "ompl-planners": _src(
        "ompl-planners",
        "Available Planners — OMPL documentation",
        "https://ompl.kavrakilab.org/planners.html",
        OMPL_DOC_VERSION,
        "official_docs",
        "Официальная страница доступных планировщиков OMPL (снимок 2026-12-21): "
        "категории, свойства и краткие описания алгоритмов.",
    ),
    "ompl-projections": _src(
        "ompl-projections",
        "Use of Projections in OMPL — OMPL documentation",
        "https://ompl.kavrakilab.org/projections.html",
        OMPL_DOC_VERSION,
        "official_docs",
        "Официальная страница OMPL о проекциях: проекции используются ProjEST, SBL, KPIECE-семейством.",
    ),
    "ompl-optimal": _src(
        "ompl-optimal",
        "Optimal Planning — OMPL documentation",
        "https://ompl.kavrakilab.org/optimalPlanning.html",
        OMPL_DOC_VERSION,
        "official_docs",
        "Официальная страница OMPL об оптимизации: цель стоимости и оптимизирующие планировщики.",
    ),
    "ompl-source-2.0.3": _src(
        "ompl-source-2.0.3",
        "OMPL 2.0.3 geometric planner headers (upstream source snapshot)",
        "https://github.com/ompl/ompl/tree/2.0.3/src/ompl/geometric/planners",
        "2.0.3",
        "official_source",
        "Исходники тега 2.0.3 использованы только для сверки требований API "
        "(наличие/отсутствие проекции); фактическая версия интеграции не проверялась.",
    ),
}

_OMPL_CLASS_PAGES: dict[str, str] = {
    "AnytimePathShortening": "AnytimePathShortening",
    "SBL": "SBL",
    "EST": "EST",
    "LBKPIECE": "LBKPIECE1",
    "BKPIECE": "BKPIECE1",
    "KPIECE": "KPIECE1",
    "RRT": "RRT",
    "RRTConnect": "RRTConnect",
    "RRTstar": "RRTstar",
    "TRRT": "TRRT",
    "PRM": "PRM",
    "PRMstar": "PRMstar",
    "FMT": "FMT",
    "BFMT": "BFMT",
    "PDST": "PDST",
    "STRIDE": "STRIDE",
    "BiTRRT": "BiTRRT",
    "LBTRRT": "LBTRRT",
    "BiEST": "BiEST",
    "ProjEST": "ProjEST",
    "LazyPRM": "LazyPRM",
    "LazyPRMstar": "LazyPRMstar",
    "SPARS": "SPARS",
    "SPARStwo": "SPARStwo",
    "LazyRRT": "LazyRRT",
}
for _planner_name, _class_name in _OMPL_CLASS_PAGES.items():
    GUIDE_SOURCES[f"ompl-class-{_planner_name}"] = _src(
        f"ompl-class-{_planner_name}",
        f"OMPL class reference: ompl::geometric::{_class_name}",
        f"https://ompl.kavrakilab.org/classompl_1_1geometric_1_1{_class_name}.html",
        OMPL_DOC_VERSION,
        "official_docs",
        "Официальная страница класса OMPL; проверено 2026-12-21.",
    )


_GENERAL_NOTE = (
    "Для OMPL/CHOMP/STOMP в v1 совместимы joints, pose, named и cartesian "
    "(ссылка на упорядоченный путь); relative допустим только при явном разрешении "
    "профиля на преобразование смещения и поддержке pose."
)
_PILZ_PROFILE_NOTE = (
    "Доступность в профиле iiwa_arm_31 указана по условию эксперимента, не измерена на установке."
)
_OMPL_PROFILE_NOTE = (
    "Доступность пары в профиле iiwa_arm_31 задана по условию эксперимента; "
    "конкретный адаптер MoveIt и версию установленного OMPL нужно проверять отдельно."
)


def _extras_for(pipeline: str, planner: str) -> list[str]:
    if pipeline == "pilz_industrial_motion_planner":
        return ["moveit-pilz"]
    if pipeline == "chomp":
        return ["moveit-chomp"]
    if pipeline == "stomp":
        return ["moveit-stomp"]
    if pipeline == "ompl":
        extras = ["ompl-planners", "moveit-ompl", f"ompl-class-{planner}"]
        if planner in {
            "SBL",
            "LBKPIECE",
            "BKPIECE",
            "KPIECE",
            "PDST",
            "ProjEST",
        }:
            extras.append("ompl-projections")
        if planner in {
            "RRTstar",
            "TRRT",
            "PRMstar",
            "FMT",
            "BFMT",
            "LBTRRT",
            "BiTRRT",
            "LazyPRMstar",
            "SPARS",
            "SPARStwo",
        }:
            extras.append("ompl-optimal")
        if planner in {"EST", "BiEST", "STRIDE", "ProjEST"}:
            extras.append("ompl-source-2.0.3")
        return extras
    return []


def _entry(
    pair_id: str,
    *,
    title: str,
    purpose: str,
    suitable_task: str,
    feature: str,
    positive: str,
    negative: str,
    goal_notes: list[str],
    requirements: list[str],
    dependencies: list[str],
    limitations: list[str],
    integration_notes: list[str],
    goals: list[str] | None = None,
) -> dict[str, Any]:
    pipeline, planner = pair_id.split("/", 1)
    if goals is None:
        goals = ["joints", "pose", "named", "cartesian"]
    source_ids = [PROFILE_SOURCE_ID, MATRIX_SOURCE_ID, *_extras_for(pipeline, planner)]
    return {
        "pair_id": pair_id,
        "pipeline": pipeline,
        "planner": planner,
        "title": title,
        "purpose": purpose,
        "suitable_task": suitable_task,
        "distinguishing_feature": feature,
        "compatible_goals": list(goals),
        "goal_notes": list(goal_notes),
        "allowed_profiles": ["normal", "slow", "compare"],
        "requirements": list(requirements),
        "selection_dependencies": list(dependencies),
        "limitations": list(limitations),
        "integration_notes": list(integration_notes),
        "positive_example": positive,
        "negative_example": negative,
        "sources": list(dict.fromkeys(source_ids)),
    }


ENTRY_DEFS: tuple[dict[str, Any], ...] = (
    _entry(
        "pilz_industrial_motion_planner/PTP",
        title="Pilz PTP",
        purpose=(
            "Точка-в-точку: синхронизированный переход по суставам к целевой "
            "конфигурации или позе без требования прямолинейного движения TCP."
        ),
        suitable_task=(
            "Вернуться в известную конфигурацию над столом или выполнить свободный "
            "переход, когда форма пути инструмента не задана."
        ),
        feature="Переход к конфигурации без требования прямой TCP",
        positive="Вернуться в известную конфигурацию над столом, когда форма пути инструмента свободна",
        negative="Не гарантирует прямой спуск инструмента",
        goals=["joints", "pose", "named"],
        goal_notes=[
            (
                "PTP в v1 совместим с joints, pose и named; как сегмент ptp внутри "
                "Pilz SEQUENCE — только с joints или pose."
            )
        ],
        requirements=["configured_pilz_pipeline"],
        dependencies=["free_transition"],
        limitations=[
            "Не гарантирует прямолинейное движение TCP: для обязательного прямого участка нужен LIN.",
            "Pilz-команда не строит обход препятствия; при требуемом обходе её нельзя подменять sampling/optimization планировщиком.",
        ],
        integration_notes=[
            _PILZ_PROFILE_NOTE,
            "Требует подключённого Pilz CommandPlanner и настроенных joint limits; форма траектории задаётся командой.",
        ],
    ),
    _entry(
        "pilz_industrial_motion_planner/LIN",
        title="Pilz LIN",
        purpose=(
            "Строго прямолинейная декартова траектория TCP между начальной и "
            "конечной позами: линейная интерполяция позиции и slerp ориентации."
        ),
        suitable_task=(
            "Опустить захват вертикально к детали по заданной прямой при "
            "соответствующих начальной и конечной позах и допустимых Cartesian limits."
        ),
        feature="Строго прямолинейный участок TCP",
        positive="Опустить захват вертикально к детали по заданной прямой при соответствующих начальной и конечной позах",
        negative="Если прямая перекрыта, не подменять её обходом",
        goals=["pose"],
        goal_notes=[
            "LIN в v1 требует goal_type pose; в SEQUENCE сегмент lin также допустим только с pose."
        ],
        requirements=[
            "configured_pilz_pipeline",
            "pose_goal",
            "cartesian_limits",
            "zero_start_velocity",
        ],
        dependencies=["strict_linear", "pose_goal"],
        limitations=[
            "Если прямая перекрыта, LIN не строит обход; нельзя подменять обязательный LIN обходным движением.",
            "Требует настроенных Cartesian limits и нулевой стартовой скорости; при нарушении joint limits планирование может не удаться.",
        ],
        integration_notes=[
            _PILZ_PROFILE_NOTE,
            "Документация Pilz: LIN принимает только стартовое состояние с нулевой скоростью и использует декартовы лимиты.",
        ],
    ),
    _entry(
        "pilz_industrial_motion_planner/CIRC",
        title="Pilz CIRC",
        purpose=(
            "Дуга в декартовом пространстве, задаваемая одним aux_ref: центром "
            "окружности или промежуточной точкой на дуге."
        ),
        suitable_task=(
            "Провести инструмент по дуге с заданным центром или промежуточной точкой "
            "из начальной позы в конечную."
        ),
        feature="Дуга с заданным центром или промежуточной точкой",
        positive="Провести инструмент по дуге с заданным центром или промежуточной точкой",
        negative="Одной конечной позы недостаточно",
        goals=["circular", "pose"],
        goal_notes=[
            (
                "CIRC совместим с circular и pose; обязателен один aux_ref (центр или "
                "промежуточная точка), в SEQUENCE сегмент circ требует pose и aux_ref."
            )
        ],
        requirements=[
            "configured_pilz_pipeline",
            "pose_goal",
            "circular_aux_ref",
            "cartesian_limits",
            "zero_start_velocity",
        ],
        dependencies=["circular_arc", "aux_ref"],
        limitations=[
            "Одной конечной позы недостаточно: без aux_ref (центр или промежуточная точка) дуга не задана.",
            "При задании центра строится более короткая дуга (полукруг не поддерживается); через промежуточную точку нельзя построить полную окружность.",
        ],
        integration_notes=[
            _PILZ_PROFILE_NOTE,
            "CIRC требует path_constraints с точкой center/interim и Cartesian limits; маршрут задаётся дугой, а не свободным обходом.",
        ],
    ),
    _entry(
        "pilz_industrial_motion_planner/SEQUENCE",
        title="Pilz SEQUENCE",
        purpose=(
            "Планирование последовательности сегментов PTP/LIN/CIRC как единой "
            "траектории с управляемыми остановками или разрешённым сглаживанием."
        ),
        suitable_task=(
            "Связать подход, прямой участок и дугу с разрешённым сглаживанием, "
            "сохраняя остановку на последней границе."
        ),
        feature="Согласованные сегменты; не склеивать через захват, ожидание или проверку",
        positive="Связать подход, прямой участок и дугу с разрешённым сглаживанием",
        negative="Нельзя сглаживать через захват, ожидание или проверку; конец — остановка",
        goals=["sequence"],
        goal_notes=[
            (
                "SEQUENCE в v1 требует goal_type sequence и непустой список segments; "
                "вложенная последовательность запрещена, последняя граница blend=stop."
            )
        ],
        requirements=["configured_pilz_pipeline", "sequence_segments"],
        dependencies=["sequence_segments", "blend_profile_allowed"],
        limitations=[
            "Нельзя сглаживать через захват, ожидание или проверку: sequence связывает только планируемые сегменты.",
            "Конец последовательности — остановка (stop); blend=profile требует разрешённого профиля; каждый сегмент проверяется по своим motion/goal/aux правилам.",
        ],
        integration_notes=[
            _PILZ_PROFILE_NOTE,
            "Документация Pilz: MotionSequenceRequest ограничивает перекрытие сфер сглаживания; при ошибке сегмента не выполняется вся последовательность.",
        ],
    ),
    _entry(
        "ompl/AnytimePathShortening",
        title="OMPL AnytimePathShortening (APS)",
        purpose=(
            "Обёртка anytime над одним или несколькими геометрическими планировщиками: "
            "повторно применяет сокращение и гибридизацию набора путей-кандидатов."
        ),
        suitable_task=(
            "За оставшееся время улучшать пути переноса сокращением и гибридизацией "
            "кандидатов от настроенных базовых планировщиков."
        ),
        feature="Улучшение найденных путей сокращением и гибридизацией",
        positive="За оставшееся время улучшать пути переноса сокращением и гибридизацией кандидатов",
        negative="Требуется поддержка соответствующего режима; не обещать улучшения за один шаг",
        goal_notes=[_GENERAL_NOTE],
        requirements=["configured_ompl_pipeline", "path_shortening_support"],
        dependencies=["path_shortening", "remaining_time"],
        limitations=[
            "Требуется поддержка режима/обёртки в интеграции и настроенные базовые планировщики.",
            "Не обещать улучшения за один шаг: сокращение и гибридизация требуют оставшегося времени и набора кандидатов.",
            "Не является доказательно оптимальной по умолчанию: MoveIt docs отмечают, что APS не proven optimal.",
        ],
        integration_notes=[
            _OMPL_PROFILE_NOTE,
            "MoveIt Rolling docs упоминают APS как meta-optimization обёртку; для работы нужны настроенные planner threads/параметры.",
        ],
    ),
    _entry(
        "ompl/SBL",
        title="OMPL SBL",
        purpose=(
            "Двунаправленный поиск деревьями от старта и цели по стратегии EST с "
            "отложенной проверкой столкновений и сеткой на проекции."
        ),
        suitable_task=(
            "Искать соединение старта и цели между стеллажами, откладывая дорогие "
            "проверки до появления кандидата при доступной проекции."
        ),
        feature="Двунаправленный ленивый поиск, отложенные проверки",
        positive="Искать соединение старта и цели между стеллажами, откладывая дорогие проверки до появления кандидата",
        negative="Отложенные проверки обязательны до исполнения",
        goal_notes=[_GENERAL_NOTE],
        requirements=["configured_ompl_pipeline", "projection_or_default_projection"],
        dependencies=["lazy_validation", "projection", "bidirectional_search"],
        limitations=[
            "Отложенные проверки обязательны до исполнения: невалидный кандидат удаляется из дерева и поиск продолжается.",
            "Нужна проекция (или проекция по умолчанию) пространства состояний; без неё OMPL выбрасывает исключение.",
        ],
        integration_notes=[
            _OMPL_PROFILE_NOTE,
            "OMPL class docs: SBL использует сетку на проекции и ленивую проверку найденного соединения.",
        ],
    ),
    _entry(
        "ompl/EST",
        title="OMPL EST",
        purpose=(
            "Однонаправленное дерево, смещающее расширение в менее исследованные "
            "области пространства по оценке плотности состояний."
        ),
        suitable_task=(
            "Исследовать слабо посещённые области конфигураций руки при выходе из "
            "стеснённой позы, когда оптимизация длины не требуется."
        ),
        feature="Расширение дерева в менее исследованные области",
        positive="Исследовать слабо посещённые области конфигураций руки при выходе из стеснённой позы",
        negative="Не гарантирует оптимальность длины",
        goal_notes=[_GENERAL_NOTE],
        requirements=["configured_ompl_pipeline"],
        dependencies=["low_density_expansion"],
        limitations=[
            "Не гарантирует оптимальность длины пути и не является optimizing-планировщиком.",
            "Оценка плотности опирается на расстояние в пространстве состояний; явная projection_evaluator не требуется для реализации EST в OMPL.",
        ],
        integration_notes=[
            _OMPL_PROFILE_NOTE,
            "OMPL class docs описывают EST как дерево с bias к областям низкой плотности; отдельного setProjectionEvaluator у класса нет.",
        ],
    ),
    _entry(
        "ompl/LBKPIECE",
        title="OMPL LBKPIECE",
        purpose=(
            "Двунаправленное исследование KPIECE с ленивой проверкой столкновений "
            "по сетке, наложенной на проекцию пространства."
        ),
        suitable_task=(
            "Исследовать обход с двух сторон по ячейкам проекции при дорогой "
            "проверке рёбер и доступной проекции."
        ),
        feature="Двунаправленное исследование по проекции с ленивыми проверками",
        positive="Исследовать обход с двух сторон по ячейкам проекции при дорогой проверке рёбер",
        negative="Нужна полезная проекция; ленивый поиск не отменяет проверку пути",
        goal_notes=[_GENERAL_NOTE],
        requirements=["configured_ompl_pipeline", "projection_or_default_projection"],
        dependencies=["projection", "lazy_validation", "bidirectional_search"],
        limitations=[
            "Нужна полезная проекция (или проекция по умолчанию); без неё планировщик не готов к запуску.",
            "Ленивый поиск не отменяет проверку выбранного пути до исполнения.",
        ],
        integration_notes=[
            _OMPL_PROFILE_NOTE,
            "MoveIt OMPL docs перечисляют LBKPIECE среди планировщиков, использующих projection_evaluator.",
        ],
    ),
    _entry(
        "ompl/BKPIECE",
        title="OMPL BKPIECE",
        purpose=(
            "Двунаправленный KPIECE: расширяет деревья от старта и цели, "
            "предпочитая граничные ячейки сетки на проекции."
        ),
        suitable_task=(
            "Соединять известные старт и цель, расширяя границы покрытия в проекции."
        ),
        feature="Двунаправленное исследование по проекции",
        positive="Соединять известные старт и цель, расширяя границы покрытия в проекции",
        negative="Проверить поддержку проекции и поиска от цели",
        goal_notes=[_GENERAL_NOTE],
        requirements=["configured_ompl_pipeline", "projection_or_default_projection"],
        dependencies=["projection", "bidirectional_search"],
        limitations=[
            "Проверить поддержку проекции (или проекции по умолчанию) и поиска от цели: без них двунаправленное исследование не обосновано.",
            "Не гарантирует оптимальность стоимости пути.",
        ],
        integration_notes=[
            _OMPL_PROFILE_NOTE,
            "MoveIt OMPL docs перечисляют BKPIECE среди планировщиков с projection_evaluator; OMPL class docs требуют две_tree расширение.",
        ],
    ),
    _entry(
        "ompl/KPIECE",
        title="OMPL KPIECE",
        purpose=(
            "Однонаправленное исследование с сеткой на проекции и предпочтением "
            "граничных ячеек, покрытых меньше соседями."
        ),
        suitable_task=(
            "Исследовать достижимые положения руки от старта с ориентацией на "
            "редко покрытые ячейки проекции."
        ),
        feature="Расширение по покрытию ячеек проекции",
        positive="Исследовать достижимые положения руки от старта с ориентацией на редко покрытые ячейки",
        negative="Без подходящей проекции это основание выбора отсутствует",
        goal_notes=[_GENERAL_NOTE],
        requirements=["configured_ompl_pipeline", "projection_or_default_projection"],
        dependencies=["projection"],
        limitations=[
            "Без подходящей проекции (или проекции по умолчанию) основание выбора KPIECE отсутствует.",
            "Не гарантирует оптимальность длины; предпочитает границу исследованной области.",
        ],
        integration_notes=[
            _OMPL_PROFILE_NOTE,
            "MoveIt OMPL docs относят KPIECE к планировщикам, использующим projection_evaluator; OMPL class docs требуют проекцию.",
        ],
    ),
    _entry(
        "ompl/RRT",
        title="OMPL RRT",
        purpose="Базовое однонаправленное случайное дерево от стартового состояния к цели.",
        suitable_task=(
            "Построить базовый однонаправленный поиск из текущего положения к "
            "допустимой области, когда краткость пути не оптимизируется."
        ),
        feature="Базовое однонаправленное дерево поиска",
        positive="Построить базовый однонаправленный поиск из текущего положения к допустимой области",
        negative="Не обещает кратчайший путь",
        goal_notes=[_GENERAL_NOTE],
        requirements=["configured_ompl_pipeline"],
        dependencies=["single_query"],
        limitations=[
            "Не обещает кратчайший путь и не является оптимальным планировщиком.",
            "Вероятностный алгоритм не даёт детерминированного результата и измерения успеха без отдельного бенчмарка.",
        ],
        integration_notes=[_OMPL_PROFILE_NOTE, "OMPL class docs: RRT расширяет дерево к случайной выборке; не optimizing."],
    ),
    _entry(
        "ompl/RRTConnect",
        title="OMPL RRTConnect",
        purpose=(
            "Двунаправленный RRT: растёт два дерева от старта и цели и пытается "
            "соединить их; в документации OMPL описан как двунаправленный вариант "
            "RRT, измеренное преимущество здесь не заявляется."
        ),
        suitable_task=(
            "Быстро найти допустимый обход препятствия между двумя известными "
            "конфигурациями при приоритете допустимого пути."
        ),
        feature="Быстрое соединение деревьев старта и цели",
        positive="Быстро найти допустимый обход препятствия между двумя известными конфигурациями",
        negative="Не гарантирует оптимальность и не заменяет обязательный LIN",
        goal_notes=[_GENERAL_NOTE],
        requirements=["configured_ompl_pipeline"],
        dependencies=["fast_feasible_detour", "bidirectional_search"],
        limitations=[
            "Не гарантирует оптимальность пути; измеренное преимущество не заявляется без бенчмарка.",
            "Не заменяет обязательный прямой участок LIN и не является доказательством безопасности.",
        ],
        integration_notes=[
            _OMPL_PROFILE_NOTE,
            "OMPL docs: RRTConnect растёт двумя деревьями; MoveIt OMPL docs относят RRTConnect к базовым быстрым планировщикам.",
        ],
    ),
    _entry(
        "ompl/RRTstar",
        title="OMPL RRT*",
        purpose=(
            "Асимптотически оптимальный RRT*: при росте бюджета сходится к "
            "оптимальному решению относительно заданной цели оптимизации."
        ),
        suitable_task=(
            "Для разового переноса улучшать стоимость пути при наличии "
            "достаточного времени и заданной функции/цели оптимизации."
        ),
        feature="Улучшение стоимости найденного решения с ростом бюджета",
        positive="Для разового переноса улучшать стоимость пути при наличии времени и заданной цели оптимизации",
        negative="При жёстком сроке нельзя обещать оптимум",
        goal_notes=[_GENERAL_NOTE],
        requirements=["configured_ompl_pipeline", "cost_function"],
        dependencies=[
            "cost_function",
            "path_cost_improvement",
            "sufficient_time",
            "single_query",
        ],
        limitations=[
            "При жёстком сроке нельзя обещать оптимум: сходимость асимптотическая и зависит от бюджета и цели оптимизации.",
            "Без заданной цели/функции стоимости аргумент улучшения стоимости не обоснован.",
        ],
        integration_notes=[
            _OMPL_PROFILE_NOTE,
            "MoveIt OMPL docs перечисляют RRT* среди optimizing-планировщиков, доступных через OMPL interface; оптимизация идёт в рамках allowed_planning_time.",
        ],
    ),
    _entry(
        "ompl/TRRT",
        title="OMPL T-RRT",
        purpose=(
            "Transition-based RRT: расширяет дерево, принимая переходы по ландшафту "
            "стоимости состояния с помощью переходных тестов."
        ),
        suitable_task=(
            "Пройти по возможности через области с малым штрафом близости к "
            "оборудованию при доступной функции стоимости."
        ),
        feature="Переходы с учётом ландшафта стоимости",
        positive="Пройти по возможности через области с малым штрафом близости к оборудованию",
        negative="Нужна доступная функция стоимости; запреты остаются жёсткими",
        goal_notes=[_GENERAL_NOTE],
        requirements=["configured_ompl_pipeline", "cost_function"],
        dependencies=["cost_function", "low_cost_transition"],
        limitations=[
            "Нужна доступная функция стоимости состояния; жёсткие запреты и столкновения остаются жёсткими, а не только штрафом.",
            "Не даёт жёстких гарантий оптимальности; ищет низкостоимостные переходы.",
        ],
        integration_notes=[
            _OMPL_PROFILE_NOTE,
            "OMPL class docs: TRRT фильтрует переходы по стоимости, используя optimization objective; MoveIt OMPL docs перечисляют T-RRT среди optimizing-планировщиков.",
        ],
    ),
    _entry(
        "ompl/PRM",
        title="OMPL PRM",
        purpose=(
            "Многоразовая вероятностная дорожная карта: строит граф опорных "
            "состояний и ищет путь в нём; выгода повторных запросов требует сохранения карты."
        ),
        suitable_task=(
            "Многократно перемещаться между ячейками одного неизменного стенда "
            "по сохраняемой карте."
        ),
        feature="Дорожная карта; выгода повторных запросов требует сохранения карты",
        positive="Многократно перемещаться между ячейками одного неизменного стенда по сохраняемой карте",
        negative="Без сохранения карты нельзя обосновывать выбор её повторным использованием",
        goal_notes=[_GENERAL_NOTE],
        requirements=["configured_ompl_pipeline"],
        dependencies=["roadmap", "map_persistence", "repeated_queries"],
        limitations=[
            "Без явного сохранения/загрузки карты (persistent roadmap) выгоду повторного использования обосновать нельзя: по умолчанию карта строится заново.",
            "Неленивый PRM не перепроверяет актуальность старой карты при изменении среды; для меняющейся сцены нужен ленивый вариант или перепланирование.",
        ],
        integration_notes=[
            _OMPL_PROFILE_NOTE,
            "MoveIt OMPL docs: PRM поддерживает persistent roadmaps через multi_query_planning_enabled/store_planner_data/load_planner_data; сохранение и загрузка доступны в OMPL 1.5.0+.",
        ],
    ),
    _entry(
        "ompl/PRMstar",
        title="OMPL PRM*",
        purpose=(
            "PRM* с автоматическим выбором числа подключений по покрытию "
            "пространства; асимптотически оптимальная дорожная карта."
        ),
        suitable_task=(
            "Улучшать стоимость маршрутов между станциями по мере расширения "
            "сохраняемой карты при наличии ресурса и проверки актуальности."
        ),
        feature="Вариант дорожной карты с асимптотической оптимизацией",
        positive="Улучшать стоимость маршрутов между станциями по мере расширения карты",
        negative="Нужны ресурс на построение и проверка актуальности карты",
        goal_notes=[_GENERAL_NOTE],
        requirements=["configured_ompl_pipeline", "cost_function"],
        dependencies=[
            "roadmap",
            "map_persistence",
            "repeated_queries",
            "cost_function",
        ],
        limitations=[
            "Нужны ресурс на построение карты и проверка актуальности; при малом бюджете нельзя обещать оптимум.",
            "Неленивый PRM* не перепроверяет старую карту при смене сцены; для небольших изменений среды нужен lazy-вариант.",
        ],
        integration_notes=[
            _OMPL_PROFILE_NOTE,
            "MoveIt OMPL docs перечисляют PRM* среди optimizing-планировщиков и среди четырёх планировщиков с persistent roadmaps (OMPL 1.5.0+).",
        ],
    ),
    _entry(
        "ompl/FMT",
        title="OMPL FMT*",
        purpose=(
            "Fast Marching Tree*: ленивая динамическая программа по заранее "
            "выбранному пакету случайных выборок с распространением фронта по стоимости."
        ),
        suitable_task=(
            "Планировать перенос по заранее выделенному пакету выборок с "
            "распространением фронта от старта по стоимости."
        ),
        feature="Пакет выборок и распространение фронта по стоимости",
        positive="Планировать перенос по заранее выделенному пакету выборок с распространением фронта по стоимости",
        negative="Проверить бюджет выборок; пакет не гарантирует решение",
        goal_notes=[_GENERAL_NOTE],
        requirements=[
            "configured_ompl_pipeline",
            "cost_function",
            "sampling_batch_budget",
        ],
        dependencies=["cost_function", "sampling_batch"],
        limitations=[
            "Проверить бюджет выборок: пакет не гарантирует решение за отведённый бюджет.",
            "Число валидных выборок должно быть выбрано заранее; асимптотическая оптимальность не означает оптимум на конечном пакете.",
        ],
        integration_notes=[
            _OMPL_PROFILE_NOTE,
            "OMPL class docs: FMT* требует заранее заданного числа выборок и выполняет ленивую динамику по стоимости; MoveIt OMPL docs перечисляет FMT среди optimizing-планировщиков.",
        ],
    ),
    _entry(
        "ompl/BFMT",
        title="OMPL BFMT*",
        purpose=(
            "Двунаправленный FMT*: растёт два фронта/дерева от старта и цели по "
            "пакету выборок, исследуя меньше пространства."
        ),
        suitable_task=(
            "Искать маршрут по пакету выборок одновременно от исходной и целевой "
            "поз при доступной цели для обратного поиска."
        ),
        feature="Двунаправленный вариант FMT",
        positive="Искать маршрут по пакету выборок одновременно от исходной и целевой поз",
        negative="Нужны доступная цель для обратного поиска и достаточный пакет",
        goal_notes=[_GENERAL_NOTE],
        requirements=[
            "configured_ompl_pipeline",
            "cost_function",
            "sampling_batch_budget",
            "goal_state_for_reverse_tree",
        ],
        dependencies=["cost_function", "sampling_batch", "bidirectional_search"],
        limitations=[
            "Нужны доступная цель для обратного поиска и достаточный пакет выборок; конечный пакет не гарантирует оптимум.",
            "Двунаправленность не отменяет проверку столкновений и ограничений пути.",
        ],
        integration_notes=[
            _OMPL_PROFILE_NOTE,
            "OMPL class docs: BFMT* выполняет два FMT* дерева от старта и цели; MoveIt OMPL docs перечисляет BFMT среди optimizing-планировщиков.",
        ],
    ),
    _entry(
        "ompl/PDST",
        title="OMPL PDST",
        purpose=(
            "Path-Directed Subdivision Tree: бинарное разбиение проекции и "
            "исследование крупных ячеек с малым числом сегментов пути."
        ),
        suitable_task=(
            "Исследовать различные участки пространства движений через его "
            "разбиение в проекции при доступном проекторе."
        ),
        feature="Исследование через разбиение проецируемого пространства",
        positive="Исследовать различные участки пространства движений через его разбиение в проекции",
        negative="Проверить наличие подходящего проектора",
        goal_notes=[_GENERAL_NOTE],
        requirements=["configured_ompl_pipeline", "projection_or_default_projection"],
        dependencies=["projection"],
        limitations=[
            "Проверить наличие подходящего проектора/проекции (или проекции по умолчанию); без неё планировщик не готов.",
            "PDST не требует метрики расстояния, но зависит от проекции и не является optimizing-планировщиком.",
        ],
        integration_notes=[
            _OMPL_PROFILE_NOTE,
            "MoveIt OMPL docs перечисляют PDST среди планировщиков, использующих projection_evaluator; OMPL class docs требуют проекцию.",
        ],
    ),
    _entry(
        "ompl/STRIDE",
        title="OMPL STRIDE",
        purpose=(
            "Search Tree with Resolution Independent Density Estimation: оценка "
            "плотности через GNAT/метрическую структуру без обязательной проекции."
        ),
        suitable_task=(
            "Искать обход в многомерном пространстве суставов с оценкой плотности "
            "по содержательной метрике расстояния."
        ),
        feature="Оценка плотности выборок через метрическую структуру",
        positive="Искать обход в многомерном пространстве суставов с оценкой плотности по расстоянию",
        negative="Требуется содержательная метрика; не выводить преимущество из числа суставов",
        goal_notes=[_GENERAL_NOTE],
        requirements=["configured_ompl_pipeline", "state_space_metric"],
        dependencies=["state_space_metric", "density_estimation"],
        limitations=[
            "Требуется содержательная метрика расстояния; число суставов само по себе не доказывает преимущество.",
            "Проекция опциональна: OMPL STRIDE не требует projection_evaluator, но может использовать проекцию для GNAT в высоких размерностях.",
        ],
        integration_notes=[
            _OMPL_PROFILE_NOTE,
            "OMPL class docs и исходники OMPL 2.0.3: STRIDE использует GNAT и не требует проекции; в отличие от EST не нужен фиксированный grid.",
        ],
    ),
    _entry(
        "ompl/BiTRRT",
        title="OMPL BiTRRT",
        purpose=(
            "Двунаправленный T-RRT: растёт два дерева от старта и цели с "
            "переходными тестами по стоимости и пытается соединить их."
        ),
        suitable_task=(
            "Соединять два положения, учитывая штрафные области при росте "
            "деревьев с обеих сторон."
        ),
        feature="Двунаправленный поиск с переходами по стоимости",
        positive="Соединять два положения, учитывая штрафные области при росте деревьев с обеих сторон",
        negative="Нужны функция стоимости и поддержка двунаправленного поиска",
        goal_notes=[_GENERAL_NOTE],
        requirements=[
            "configured_ompl_pipeline",
            "cost_function",
            "goal_state_for_reverse_tree",
        ],
        dependencies=["cost_function", "bidirectional_search"],
        limitations=[
            "Нужны функция стоимости состояния и поддержка двунаправленного поиска от цели.",
            "Жёсткие запреты и столкновения остаются жёсткими; оптимальность пути не гарантируется.",
        ],
        integration_notes=[
            _OMPL_PROFILE_NOTE,
            "OMPL class docs: BiTRRT растёт двумя T-RRT деревьями и соединяет их; функция стоимости обязательна для переходных тестов.",
        ],
    ),
    _entry(
        "ompl/LBTRRT",
        title="OMPL LBTRRT",
        purpose=(
            "Lower Bound Tree RRT: асимптотически почти-оптимальный RRT, "
            "гарантирующий решение в пределах постоянного множителя от оптимума."
        ),
        suitable_task=(
            "Для переноса с ограниченным временем рассмотреть компромисс скорости "
            "поиска и качества по нижней оценке."
        ),
        feature="Компромисс качества пути и поиска через нижнюю оценку",
        positive="Для переноса с ограниченным временем рассмотреть компромисс скорости поиска и качества по нижней оценке",
        negative="Параметры приближения задаёт профиль; не обещать точный оптимум",
        goal_notes=[_GENERAL_NOTE],
        requirements=["configured_ompl_pipeline", "cost_function"],
        dependencies=["cost_function", "lower_bound_quality_tradeoff"],
        limitations=[
            "Параметры приближения задаёт профиль; не обещать точный оптимум — гарантия асимптотически в пределах постоянного множителя.",
            "Качество зависит от расстояния/метрики и бюджета; без функции стоимости обоснование качества неполно.",
        ],
        integration_notes=[
            _OMPL_PROFILE_NOTE,
            "OMPL class docs и MoveIt OMPL docs: LBTRRT — asymptotically near-optimal планировщик, доступный как optimizing.",
        ],
    ),
    _entry(
        "ompl/BiEST",
        title="OMPL BiEST",
        purpose=(
            "Двунаправленное расширение EST: два дерева от старта и цели "
            "смещаются в менее исследованные области пространства."
        ),
        suitable_task=(
            "Исследовать редко посещаемые конфигурации с двух сторон между станциями."
        ),
        feature="Двунаправленное расширение EST",
        positive="Исследовать редко посещаемые конфигурации с двух сторон между станциями",
        negative="Нужна возможность расширять дерево от цели",
        goal_notes=[_GENERAL_NOTE],
        requirements=["configured_ompl_pipeline", "goal_state_for_reverse_tree"],
        dependencies=["low_density_expansion", "bidirectional_search"],
        limitations=[
            "Нужна возможность расширять дерево от цели (доступная цель для обратного поиска).",
            "Не гарантирует оптимальность длины; явная проекция для реализации BiEST в OMPL не требуется.",
        ],
        integration_notes=[
            _OMPL_PROFILE_NOTE,
            "OMPL class docs: BiEST — двунаправленный аналог EST с оценкой плотности; отдельного setProjectionEvaluator у класса нет.",
        ],
    ),
    _entry(
        "ompl/ProjEST",
        title="OMPL ProjEST",
        purpose=(
            "EST с сеткой/оценкой плотности на выбранной проекции пространства "
            "состояний: исследование смещается в менее посещённые ячейки."
        ),
        suitable_task=(
            "Исследовать позы манипулятора по плотности в выбранной проекции "
            "при наличии проекции в профиле/пространстве состояний."
        ),
        feature="EST с оценкой плотности в проекции",
        positive="Исследовать позы манипулятора по плотности в выбранной проекции",
        negative="Нельзя обосновать выбор проекцией, которой нет в профиле",
        goal_notes=[_GENERAL_NOTE],
        requirements=["configured_ompl_pipeline", "projection_or_default_projection"],
        dependencies=["projection", "density_estimation"],
        limitations=[
            "Нельзя обосновать выбор проекцией, которой нет в профиле или пространстве состояний.",
            "Если проекция не задана и нет проекции по умолчанию, OMPL выбрасывает исключение (setProjectionEvaluator/документация класса).",
        ],
        integration_notes=[
            _OMPL_PROFILE_NOTE,
            "OMPL class docs: ProjEST требует projection evaluator; без проекции по умолчанию OMPL выбрасывает исключение.",
        ],
    ),
    _entry(
        "ompl/LazyPRM",
        title="OMPL LazyPRM",
        purpose=(
            "PRM с ленивой проверкой валидности вершины/ребра только при "
            "попадании в путь-кандидат."
        ),
        suitable_task=(
            "Планировать повторные перемещения по карте при дорогих проверках "
            "столкновений и стабильной сцене."
        ),
        feature="Дорожная карта с отложенной проверкой рёбер",
        positive="Планировать повторные перемещения по карте при дорогих проверках столкновений",
        negative="Проверять выбранные рёбра и актуальность сцены",
        goal_notes=[_GENERAL_NOTE],
        requirements=["configured_ompl_pipeline"],
        dependencies=["roadmap", "map_persistence", "lazy_validation"],
        limitations=[
            "Проверять выбранные рёбра до исполнения и актуальность сцены; ленивая проверка не отменяет валидацию пути.",
            "При изменении сцены ленивый вариант перепроверяет нужные узлы/рёбра, но старые проверки новой сцены не гарантируют.",
        ],
        integration_notes=[
            _OMPL_PROFILE_NOTE,
            "MoveIt OMPL docs: LazyPRM поддерживает persistent roadmaps (OMPL 1.5.0+) и перепроверяет валидность узлов/рёбер по необходимости.",
        ],
    ),
    _entry(
        "ompl/LazyPRMstar",
        title="OMPL LazyPRM*",
        purpose=(
            "Lazy PRM*: сочетание ленивой проверки вершин/рёбер и "
            "асимптотически оптимального расширения дорожной карты."
        ),
        suitable_task=(
            "На стабильном стенде сочетать расширение оптимизируемой карты и "
            "отложенные проверки столкновений."
        ),
        feature="Ленивые проверки и асимптотическая оптимизация карты",
        positive="На стабильном стенде сочетать расширение оптимизируемой карты и отложенные проверки",
        negative="Не обещать оптимум малого пакета или перенос старых проверок в новую сцену",
        goal_notes=[_GENERAL_NOTE],
        requirements=["configured_ompl_pipeline", "cost_function"],
        dependencies=[
            "roadmap",
            "map_persistence",
            "lazy_validation",
            "cost_function",
        ],
        limitations=[
            "Не обещать оптимум малого пакета: оптимизация асимптотическая и требует бюджета/расширения карты.",
            "Не переносить старые проверки в новую сцену; ленивые проверки выбранных рёбер обязательны до исполнения.",
        ],
        integration_notes=[
            _OMPL_PROFILE_NOTE,
            "MoveIt OMPL docs: LazyPRM* поддерживает persistent roadmaps и перепроверяет валидность при поиске; входит в optimizing-планировщики.",
        ],
    ),
    _entry(
        "ompl/SPARS",
        title="OMPL SPARS",
        purpose=(
            "Разреженная дорожная карта (spanner) с асимптотической "
            "почти-оптимальностью и осмысленным критерием остановки."
        ),
        suitable_task=(
            "Строить разреженную карту для множества маршрутов с допустимым "
            "приближением стоимости."
        ),
        feature="Разреженная дорожная карта, приближённое качество",
        positive="Строить разреженную карту для множества маршрутов с допустимым приближением",
        negative="Не подходит как обещание точного минимума стоимости",
        goal_notes=[_GENERAL_NOTE],
        requirements=["configured_ompl_pipeline", "cost_function"],
        dependencies=["roadmap", "approximate_near_optimal"],
        limitations=[
            "Не подходит как обещание точного минимума стоимости: даёт асимптотическую почти-оптимальность в пределах постоянного множителя.",
            "Без сравнительных данных не ранжировать выше SPARStwo.",
        ],
        integration_notes=[
            _OMPL_PROFILE_NOTE,
            "OMPL class docs: SPARS — sparse roadmap spanner с asymptotic near-optimality; MoveIt OMPL docs перечисляет SPARS среди optimizing-планировщиков.",
        ],
    ),
    _entry(
        "ompl/SPARStwo",
        title="OMPL SPARStwo (SPARS2)",
        purpose=(
            "SPARS2: вариант разреженной карты с другим построением интерфейсов "
            "и поиском кратчайших путей через них (без плотного графа D)."
        ),
        suitable_task=(
            "Рассмотреть альтернативное построение разреженной карты для "
            "повторных запросов на стенде."
        ),
        feature="Вариант разреженной карты с иной организацией построения",
        positive="Рассмотреть альтернативное построение разреженной карты для повторных запросов на стенде",
        negative="Без сравнительных данных не ранжировать выше SPARS",
        goal_notes=[_GENERAL_NOTE],
        requirements=["configured_ompl_pipeline", "cost_function"],
        dependencies=["roadmap", "approximate_near_optimal", "alternative_interface_build"],
        limitations=[
            "Без сравнительных данных не ранжировать выше SPARS: обе пары равнозначны без подтверждённого измерения.",
            "Асимптотическая почти-оптимальность не равна точному минимуму стоимости.",
        ],
        integration_notes=[
            _OMPL_PROFILE_NOTE,
            "OMPL class docs: SPARStwo работает через сходную механику, но иначе определяет интерфейсы и кратчайшие пути; MoveIt OMPL docs перечисляет SPARS2 среди optimizing.",
        ],
    ),
    _entry(
        "ompl/LazyRRT",
        title="OMPL LazyRRT",
        purpose=(
            "Lazy RRT: оптимистично растёт деревом без немедленной проверки "
            "ветвей, проверяя найденный путь и удаляя невалидные сегменты."
        ),
        suitable_task=(
            "Искать разовый путь деревом, откладывая дорогую проверку ветвей до "
            "нахождения кандидата."
        ),
        feature="Дерево с отложенной проверкой пути",
        positive="Искать разовый путь деревом, откладывая дорогую проверку ветвей до нахождения кандидата",
        negative="Требуется проверка всей выбранной ветви",
        goal_notes=[_GENERAL_NOTE],
        requirements=["configured_ompl_pipeline"],
        dependencies=["lazy_validation"],
        limitations=[
            "Требуется проверка всей выбранной ветви до исполнения; невалидные сегменты удаляются, поиск продолжается.",
            "Не гарантирует оптимальность; OMPL docs не заявляют доказанного преимущества по времени перед другими планировщиками.",
        ],
        integration_notes=[
            _OMPL_PROFILE_NOTE,
            "OMPL class docs: LazyRRT не проверяет путь при росте к qm, а проверяет найденный путь и удаляет невалидные сегменты.",
        ],
    ),
    _entry(
        "chomp/CHOMP",
        title="CHOMP",
        purpose=(
            "CHOMP: градиентная оптимизация траектории из начального приближения "
            "по гладкости и стоимости удаления от препятствий."
        ),
        suitable_task=(
            "Уточнить доступную начальную траекторию переноса по гладкости и "
            "удалению от препятствий с использованием градиента."
        ),
        feature="Градиентная оптимизация гладкости и обхода препятствий",
        positive="Уточнить доступную начальную траекторию переноса по гладкости и удалению от препятствий с использованием градиента",
        negative="Проверить инициализацию и доступность нужной модели стоимости; возможен локальный минимум",
        goal_notes=[_GENERAL_NOTE],
        requirements=[
            "configured_chomp_pipeline",
            "initial_trajectory",
            "cost_function",
        ],
        dependencies=["cost_function", "initial_trajectory", "gradient_smoothness"],
        limitations=[
            "Проверить инициализацию и доступность нужной модели стоимости; возможен локальный минимум и неудача из плохого начального приближения.",
            "Локальная оптимизация не заменяет глобальный поиск обхода; настройка параметров и obstacles влияет на результат.",
        ],
        integration_notes=[
            (
                "Доступность пары в профиле iiwa_arm_31 задана по условию эксперимента; "
                "конкретный плагин CHOMP и его параметры нужно проверять на установке."
            ),
            "MoveIt CHOMP docs: оптимизирует начальную (возможно невалидную) траекторию; доступны методы инициализации, включая путь существующего планировщика (fillTrajectory).",
        ],
    ),
    _entry(
        "stomp/STOMP",
        title="STOMP",
        purpose=(
            "STOMP: стохастическая оптимизация траектории случайными возмущениями "
            "вокруг начальной (возможно невалидной) траектории по сумме штрафов."
        ),
        suitable_task=(
            "Улучшать траекторию по штрафам, сравнивая случайные возмущения, "
            "в том числе без аналитического градиента."
        ),
        feature="Стохастическая оптимизация траектории",
        positive="Улучшать траекторию по штрафам, сравнивая случайные возмущения, в том числе без аналитического градиента",
        negative="Проверить инициализацию, доступные штрафы и бюджет итераций",
        goal_notes=[_GENERAL_NOTE],
        requirements=[
            "configured_stomp_pipeline",
            "initial_trajectory",
            "cost_function",
            "iteration_budget",
        ],
        dependencies=["cost_function", "initial_trajectory", "stochastic_rollouts"],
        limitations=[
            "Проверить инициализацию, доступные штрафы и бюджет итераций/роллаутов; без них оптимизация не обоснована.",
            "Поддержка пользовательских функций стоимости через MoveIt planning plugin API на срезе документации находится в исследовании; не считать её доступной без проверки.",
        ],
        integration_notes=[
            (
                "Доступность пары в профиле iiwa_arm_31 задана по условию эксперимента; "
                "пакет stomp_moveit и версию плагина нужно проверять на установке."
            ),
            "MoveIt STOMP docs: требует пакет stomp_moveit и параметры num_timesteps/iterations/rollouts; не требует градиентов, но использует штрафы столкновений/ограничений/гладкости.",
        ],
    ),
)

def _slug(pair_id: str) -> str:
    return pair_id.replace("/", "-").replace("_", "-").lower()


def _base_pipeline_fact(pair_id: str) -> str:
    pipeline = pair_id.split("/", 1)[0]
    return {
        "pilz_industrial_motion_planner": "pilz_pipeline_configured",
        "ompl": "ompl_pipeline_configured",
        "chomp": "chomp_pipeline_configured",
        "stomp": "stomp_pipeline_configured",
    }[pipeline]


def _with_pipeline_fact(pair_id: str, facts: list[str]) -> list[str]:
    base = _base_pipeline_fact(pair_id)
    ordered = list(facts)
    if base not in ordered:
        ordered.insert(0, base)
    return ordered


def _positive(
    pair_id: str,
    *,
    goal_type: str,
    task: str,
    facts: list[str],
    rationale: str,
    basis: str | None = None,
) -> dict[str, Any]:
    slug = _slug(pair_id)
    if basis == "capability":
        basis = None
    return {
        "id": f"positive-{slug}",
        "kind": "positive",
        "pair_id": pair_id,
        "group_id": f"teach-group-{slug}",
        "scene_id": f"teach-scene-{slug}-positive",
        "task": task,
        "action": "motion",
        "goal_type": goal_type,
        "facts": _with_pipeline_fact(pair_id, facts),
        "expected": "select",
        "expected_pairs": [pair_id],
        "alternative_pairs": [],
        "rationale": rationale,
        "basis": basis,
        "benchmark_ref": None,
    }


def _negative(
    pair_id: str,
    *,
    goal_type: str,
    task: str,
    facts: list[str],
    rationale: str,
    expected: str = "prohibited",
    basis: str | None = "constraint",
    alternatives: list[str] | None = None,
) -> dict[str, Any]:
    slug = _slug(pair_id)
    if basis == "capability":
        basis = None
    return {
        "id": f"counterexample-{slug}",
        "kind": "counterexample",
        "pair_id": pair_id,
        "group_id": f"teach-group-{slug}",
        "scene_id": f"teach-scene-{slug}-negative",
        "task": task,
        "action": "motion",
        "goal_type": goal_type,
        "facts": _with_pipeline_fact(pair_id, facts),
        "expected": expected,
        "expected_pairs": [],
        "alternative_pairs": list(alternatives or []),
        "rationale": rationale,
        "basis": basis,
        "benchmark_ref": None,
    }


TEACHING_CASE_DEFS: tuple[dict[str, Any], ...] = (
    _positive(
        "pilz_industrial_motion_planner/PTP",
        goal_type="joints",
        task="Свободный возврат манипулятора в домашнюю конфигурацию по суставам над столом; форма пути TCP не задана.",
        facts=["free_transition", "no_mandatory_cartesian_form", "joints_goal"],
        rationale="Свободный переход без обязательной формы движения и без обхода — случай эвристики v1-preferences-1, рекомендующей PTP.",
        basis="heuristic",
    ),
    _negative(
        "pilz_industrial_motion_planner/PTP",
        goal_type="pose",
        task="Спуск захвата к детали должен быть строго вертикальным прямым участком, но предлагается PTP.",
        facts=["strict_linear_required", "pose_goal", "cartesian_line_corridor", "cartesian_limits_configured", "zero_start_velocity"],
        rationale="PTP не гарантирует прямолинейное движение TCP; обязательный прямой спуск требует LIN при подтверждённых Cartesian limits и нулевой стартовой скорости.",
        alternatives=["pilz_industrial_motion_planner/LIN"],
    ),
    _positive(
        "pilz_industrial_motion_planner/LIN",
        goal_type="pose",
        task="Вертикальный спуск захвата по заданной прямой к детали; начальная и конечная позы известны, прямой коридор свободен.",
        facts=["strict_linear_required", "pose_goal", "cartesian_limits_configured", "zero_start_velocity"],
        rationale="LIN строит строго линейную декартову траекторию между позами с линейной интерполяцией позиции и slerp ориентации.",
        basis="constraint",
    ),
    _negative(
        "pilz_industrial_motion_planner/LIN",
        goal_type="pose",
        task="Прямой коридор обязательного LIN перекрыт препятствием; обходной планировщик пытаются подставить вместо LIN.",
        facts=["strict_linear_required", "pose_goal", "direct_path_blocked", "detour_substitution_forbidden"],
        rationale="LIN не строит обход, а обязательный прямой участок нельзя подменять обходом: прямой путь перекрыт, поэтому выбор заблокирован и альтернативной пары нет.",
        expected="blocked",
        alternatives=[],
    ),
    _positive(
        "pilz_industrial_motion_planner/CIRC",
        goal_type="circular",
        task="Провести инструмент по дуге вокруг препятствия с заданным центром дуги из стартовой позы в целевую.",
        facts=["circular_arc_required", "pose_goal", "aux_ref_center", "cartesian_limits_configured", "zero_start_velocity"],
        rationale="CIRC строит дугу по aux_ref: при заданном центре выбирается более короткая дуга между позами.",
        basis="constraint",
    ),
    _negative(
        "pilz_industrial_motion_planner/CIRC",
        goal_type="pose",
        task="Задана только конечная поза без центра и без промежуточной точки, но выбирают CIRC.",
        facts=["circular_arc_required", "pose_goal", "aux_ref_missing"],
        rationale="Одной конечной позы недостаточно: CIRC требует один aux_ref типа центр или промежуточная точка.",
    ),
    _positive(
        "pilz_industrial_motion_planner/SEQUENCE",
        goal_type="sequence",
        task="Связать подход LIN, дугу CIRC с промежуточной точкой и остановку над местом укладки с разрешённым сглаживанием профилем.",
        facts=["sequence_required", "segments_lin_and_circ", "blend_profile_allowed", "last_blend_stop"],
        rationale="SEQUENCE планирует согласованные сегменты за один вызов; последняя граница stop, а blend:profile разрешён профилем.",
        basis="constraint",
    ),
    _negative(
        "pilz_industrial_motion_planner/SEQUENCE",
        goal_type="sequence",
        task="Последовательность пытаются сгладить через захват, ожидание и проверку, а профиль сглаживания не разрешён.",
        facts=["sequence_requested", "non_motion_boundary_inside", "blend_profile_not_allowed"],
        rationale="Нельзя сглаживать через захват, ожидание или проверку; конец последовательности — остановка, blend:profile требует разрешённого профиля.",
    ),
    _positive(
        "ompl/AnytimePathShortening",
        goal_type="pose",
        task="После первого допустимого переноса осталось время; настроены базовые планировщики и нужно сократить и гибридизировать пути-кандидаты.",
        facts=["path_shortening_supported", "underlying_planners_configured", "remaining_time_available"],
        rationale="APS — anytime-обёртка, повторно применяющая shortcutting и гибридизацию к набору путей; улучшение требует времени.",
    ),
    _negative(
        "ompl/AnytimePathShortening",
        goal_type="pose",
        task="Ожидается гарантированное улучшение пути за один шаг без поддержки обёртки и без оставшегося бюджета времени.",
        facts=["one_step_improvement_expected", "wrapper_support_absent", "remaining_time_absent"],
        rationale="Требуется поддержка режима и время; APS не обещает улучшения за один шаг и не является доказательно оптимальной обёрткой.",
    ),
    _positive(
        "ompl/SBL",
        goal_type="pose",
        task="Соединить старт и цель по разные стороны стеллажа; проверка рёбер дорогая, проекция задана, допустима отложенная проверка кандидата.",
        facts=["bidirectional_search", "projection_configured", "lazy_validation_allowed"],
        rationale="SBL — двунаправленный EST с ленивой проверкой соединения; сетка на проекции направляет расширение.",
    ),
    _negative(
        "ompl/SBL",
        goal_type="pose",
        task="Кандидат найден ленивым поиском, но путь пытаются исполнять без проверки отложенных столкновений.",
        facts=["lazy_candidate_found", "projection_configured", "execution_before_validation"],
        rationale="Отложенные проверки SBL обязательны до исполнения: невалидные части удаляются из дерева.",
    ),
    _positive(
        "ompl/EST",
        goal_type="joints",
        task="Рука в стеснённой позе; нужно выйти из неё, исследуя слабо посещённые области конфигураций, без требования кратчайшего пути.",
        facts=["low_density_expansion_needed", "joints_goal", "no_length_optimality_required"],
        rationale="EST смещает расширение дерева в области с низкой плотностью и не является optimizing-планировщиком.",
    ),
    _negative(
        "ompl/EST",
        goal_type="pose",
        task="Для EST требуют гарантированный кратчайший путь с оптимумом длины за ограниченное время.",
        facts=["length_optimality_required", "strict_time_limit"],
        rationale="EST не гарантирует оптимальность длины; при требовании гарантированного оптимума нельзя подменять его другой парой без подтверждённой гарантии — альтернатива не задаётся.",
    ),
    _positive(
        "ompl/LBKPIECE",
        goal_type="pose",
        task="Обход с двух сторон по ячейкам проекции при дорогой проверке рёбер; проекция доступна.",
        facts=["projection_configured", "bidirectional_search", "lazy_validation_allowed"],
        rationale="LBKPIECE — двунаправленный KPIECE с ленивыми проверками; ячейка проекции направляет расширение.",
    ),
    _negative(
        "ompl/LBKPIECE",
        goal_type="pose",
        task="Полезная проекция отсутствует и проекция по умолчанию не зарегистрирована, но LBKPIECE выбирают по названию.",
        facts=["projection_absent", "no_default_projection", "lazy_validation_expected"],
        rationale="LBKPIECE требует проекцию; ленивый поиск не отменяет проверку выбранного пути и не создаёт проекцию.",
    ),
    _positive(
        "ompl/BKPIECE",
        goal_type="joints",
        task="Известны старт и цель; нужно двунаправленно расширять границы покрытия проекции при готовой проекции.",
        facts=["projection_configured", "bidirectional_search", "joints_goal"],
        rationale="BKPIECE растёт двумя деревьями и предпочитает граничные ячейки сетки на проекции.",
    ),
    _negative(
        "ompl/BKPIECE",
        goal_type="pose",
        task="Нет доступной проекции и недоступна цель для поиска от цели, но BKPIECE всё равно указывают.",
        facts=["projection_absent", "reverse_goal_unavailable"],
        rationale="Нужно проверить проекцию и поиск от цели: без них BKPIECE не может обоснованно расширять два дерева.",
    ),
    _positive(
        "ompl/KPIECE",
        goal_type="joints",
        task="Исследовать достижимые положения руки от старта, предпочитая редко покрытые граничные ячейки проекции.",
        facts=["projection_configured", "single_start_search", "joints_goal"],
        rationale="KPIECE использует сетку на проекции и отдаёт предпочтение границе исследованной области.",
    ),
    _negative(
        "ompl/KPIECE",
        goal_type="pose",
        task="Нет подходящей проекции, но KPIECE выбирают только потому, что он упомянут в списке пар.",
        facts=["projection_absent", "selection_basis_only_name"],
        rationale="Без подходящей проекции основание выбора KPIECE отсутствует; наличие имени в каталоге не доказывает применимость.",
    ),
    _positive(
        "ompl/RRT",
        goal_type="pose",
        task="Построить базовый однонаправленный поиск из текущего положения к допустимой области, не оптимизируя длину.",
        facts=["single_query", "no_cost_optimization_required"],
        rationale="RRT — базовое однонаправленное дерево; он не обещает кратчайший путь, поэтому подходит без требования оптимизации.",
    ),
    _negative(
        "ompl/RRT",
        goal_type="pose",
        task="От RRT ожидают кратчайший оптимальный путь при фиксированном сроке.",
        facts=["shortest_path_expected", "strict_time_limit"],
        rationale="RRT не обещает кратчайший путь; RRT* даёт лишь асимптотическую оптимальность, поэтому при требовании гарантированного оптимума альтернатива не подставляется.",
    ),
    _positive(
        "ompl/RRTConnect",
        goal_type="pose",
        task="Быстро обойти препятствие между двумя известными конфигурациями; приоритет — допустимый обход, а не оптимизация стоимости.",
        facts=["detour_required", "fast_feasible_preference", "bidirectional_search"],
        rationale="RRTConnect соединяет деревья старта и цели и соответствует эвристике быстрого допустимого обхода.",
        basis="heuristic",
    ),
    _negative(
        "ompl/RRTConnect",
        goal_type="pose",
        task="Обход RRTConnect пытаются выдать за обязательный прямой спуск вместо LIN.",
        facts=["strict_linear_required", "detour_substitution_attempted", "pilz_pipeline_configured", "pose_goal", "cartesian_limits_configured", "zero_start_velocity"],
        rationale="RRTConnect не гарантирует оптимальность и не заменяет обязательный LIN; прямой спуск должен остаться LIN при подтверждённых пилотных условиях позы, Cartesian limits и нулевой стартовой скорости.",
        alternatives=["pilz_industrial_motion_planner/LIN"],
    ),
    _positive(
        "ompl/RRTstar",
        goal_type="pose",
        task="Одиночный перенос при достаточном времени и заданной функции стоимости; нужно улучшать стоимость пути.",
        facts=["single_query", "sufficient_time", "cost_function_configured", "path_cost_improvement_preference"],
        rationale="RRT* асимптотически улучшает стоимость относительно заданной цели оптимизации при достаточном времени.",
        basis="heuristic",
    ),
    _negative(
        "ompl/RRTstar",
        goal_type="pose",
        task="Жёсткий срок без запаса времени, но от RRT* требуют гарантировать точный оптимум.",
        facts=["strict_time_limit", "sufficient_time_absent", "exact_optimum_expected", "cost_function_configured"],
        rationale="При жёстком сроке нельзя обещать оптимум: сходимость RRT* асимптотическая и зависит от бюджета.",
    ),
    _positive(
        "ompl/TRRT",
        goal_type="pose",
        task="Пройти по возможности через области с малым штрафом близости к оборудованию при доступной функции стоимости состояния.",
        facts=["cost_function_configured", "soft_cost_areas", "hard_collision_constraints"],
        rationale="T-RRT использует переходные тесты по стоимости состояния, чтобы искать низкостоимостные переходы.",
    ),
    _negative(
        "ompl/TRRT",
        goal_type="pose",
        task="Функция стоимости отсутствует, а жёсткие запреты пытаются заменить мягким штрафом T-RRT.",
        facts=["cost_function_absent", "hard_constraint_relaxation_attempted"],
        rationale="TRRT требует доступную функцию стоимости; жёсткие запреты и столкновения остаются жёсткими.",
    ),
    _positive(
        "ompl/PRM",
        goal_type="named",
        task="Повторные перемещения между именованными ячейками одного неизменного стенда по сохранённой дорожной карте.",
        facts=["repeated_queries", "same_scene", "map_persistence_configured", "named_goal"],
        rationale="PRM — многоразовая карта; выгода повторного использования появляется при сохранении карты на неизменной сцене.",
        basis="heuristic",
    ),
    _negative(
        "ompl/PRM",
        goal_type="pose",
        task="Сцена меняется между запросами, сохранение карты не включено, но PRM выбирают ради гарантированной экономии.",
        facts=["repeated_queries", "same_scene_false", "map_persistence_unknown", "non_lazy_variant"],
        rationale="Без сохранения карты и неизменной сцены аргумент повторного использования не обоснован; PRM остаётся допустимой парой, но предпочтение не определено.",
        expected="no_preference",
        basis=None,
    ),
    _positive(
        "ompl/PRMstar",
        goal_type="pose",
        task="Несколько станций на неизменном стенде; карта сохраняется и расширяется, нужно улучшать стоимость маршрутов.",
        facts=["repeated_queries", "same_scene", "map_persistence_configured", "cost_function_configured"],
        rationale="PRM* автоматически увеличивает подключения по покрытию и асимптотически улучшает стоимость по мере роста карты.",
        basis="heuristic",
    ),
    _negative(
        "ompl/PRMstar",
        goal_type="pose",
        task="Очень маленький бюджет, сцена изменилась после сохранения карты, но от PRM* ожидают оптимум и перенос старых проверок.",
        facts=["small_budget", "scene_changed_since_map", "map_persistence_configured", "cost_function_configured", "old_checks_reuse_attempted"],
        rationale="Нужны ресурс на построение и проверка актуальности; неленивый PRM* не перепроверяет старую карту при изменении сцены.",
    ),
    _positive(
        "ompl/FMT",
        goal_type="pose",
        task="Перенос по заранее выделенному пакету выборок; фронт распространяется от старта по стоимости.",
        facts=["sampling_batch_allocated", "cost_function_configured", "single_start_front"],
        rationale="FMT* выполняет ленивую динамику по заранее выбранному пакету выборок с распространением в cost-to-come.",
    ),
    _negative(
        "ompl/FMT",
        goal_type="pose",
        task="Пакет выборок не выделен и очень мал, но от FMT ожидают гарантированное решение и оптимум.",
        facts=["sampling_batch_absent", "solution_guarantee_expected", "finite_budget"],
        rationale="FMT требует заранее выбрать пакет выборок; конечный пакет не гарантирует решение.",
    ),
    _positive(
        "ompl/BFMT",
        goal_type="pose",
        task="Пакет выборок выделен; искать маршрут одновременно от стартовой и целевой поз, цель доступна для обратного фронта.",
        facts=["sampling_batch_allocated", "cost_function_configured", "goal_state_for_reverse_tree"],
        rationale="BFMT* растёт двумя FMT* фронтами от старта и цели по пакету выборок, исследуя меньше пространства.",
    ),
    _negative(
        "ompl/BFMT",
        goal_type="pose",
        task="Нет пригодной цели для обратного поиска и не выделен пакет выборок, но выбирают BFMT.",
        facts=["reverse_goal_unavailable", "sampling_batch_absent"],
        rationale="BFMT нужны доступная цель для обратного поиска и достаточный пакет выборок.",
    ),
    _positive(
        "ompl/PDST",
        goal_type="cartesian",
        task="Исследовать участки упорядоченного пути через бинарное разбиение проекции; доступный проектор задан.",
        facts=["projection_configured", "ordered_path_goal", "no_distance_metric_required"],
        rationale="PDST разбивает проекцию и исследует крупные ячейки с малым числом сегментов, не требуя метрики расстояния.",
    ),
    _negative(
        "ompl/PDST",
        goal_type="pose",
        task="Подходящий проектор/проекция отсутствует, но PDST выбирают без проверки проекции.",
        facts=["projection_absent", "no_default_projection"],
        rationale="PDST требует проекцию; без проектора или проекции по умолчанию основание выбора отсутствует.",
    ),
    _positive(
        "ompl/STRIDE",
        goal_type="pose",
        task="Многомерное пространство суставов; требуется оценка плотности по содержательной метрике расстояния, проекция не задана.",
        facts=["state_space_metric_configured", "no_projection_provided", "density_estimation_needed"],
        rationale="STRIDE использует GNAT и не требует проекции; содержательная метрика расстояния достаточна для оценки плотности.",
    ),
    _negative(
        "ompl/STRIDE",
        goal_type="pose",
        task="Метрика расстояния бессодержательна (все состояния эквивалентны), но число суставов выдают за преимущество STRIDE.",
        facts=["state_space_metric_uninformative", "joint_count_as_advantage_claim"],
        rationale="STRIDE требует содержательную метрику; число суставов само по себе не доказывает преимущество.",
    ),
    _positive(
        "ompl/BiTRRT",
        goal_type="pose",
        task="Соединить две позы через штрафные области, расширяя деревья с обеих сторон при доступной функции стоимости.",
        facts=["cost_function_configured", "goal_state_for_reverse_tree", "bidirectional_search"],
        rationale="BiTRRT растёт двумя T-RRT деревьями с переходными тестами по стоимости и соединяет их.",
    ),
    _negative(
        "ompl/BiTRRT",
        goal_type="pose",
        task="Нет функции стоимости и цель недоступна для обратного дерева, но BiTRRT выбирают.",
        facts=["cost_function_absent", "reverse_goal_unavailable"],
        rationale="BiTRRT требуются функция стоимости для переходных тестов и поддержка двунаправленного поиска от цели.",
    ),
    _positive(
        "ompl/LBTRRT",
        goal_type="pose",
        task="Перенос с ограниченным временем; нужен компромисс скорости поиска и качества по нижней оценке при функции стоимости.",
        facts=["cost_function_configured", "limited_time_budget", "quality_tradeoff_allowed"],
        rationale="LBTRRT даёт асимптотическую почти-оптимальность и позволяет торговать скоростью поиска и качеством.",
    ),
    _negative(
        "ompl/LBTRRT",
        goal_type="pose",
        task="Ожидается точный минимум стоимости при малом времени, причём функция стоимости не задана.",
        facts=["cost_function_absent", "exact_optimum_expected", "sufficient_time_absent"],
        rationale="LBTRRT гарантирует качество лишь асимптотически в пределах постоянного множителя; точный оптимум не обещается.",
    ),
    _positive(
        "ompl/BiEST",
        goal_type="joints",
        task="Исследовать редко посещаемые конфигурации с двух сторон между станциями; цель доступна для обратного дерева.",
        facts=["low_density_expansion_needed", "goal_state_for_reverse_tree", "joints_goal"],
        rationale="BiEST — двунаправленный EST; расширяет оба дерева в менее исследованные области без требования оптимальности.",
    ),
    _negative(
        "ompl/BiEST",
        goal_type="pose",
        task="Цель недоступна для расширения обратного дерева, но BiEST всё равно выбирают.",
        facts=["reverse_goal_unavailable", "single_goal_region_only"],
        rationale="BiEST требует доступную цель для расширения второго дерева; двунаправленность нельзя обеспечить без цели.",
    ),
    _positive(
        "ompl/ProjEST",
        goal_type="pose",
        task="Исследовать позы манипулятора по плотности в явно выбранной проекции суставов; проекция в профиле задана.",
        facts=["projection_configured", "density_estimation_required", "pose_goal"],
        rationale="ProjEST использует сетку на проекции для оценки плотности и смещения расширения в менее посещённые ячейки.",
    ),
    _negative(
        "ompl/ProjEST",
        goal_type="pose",
        task="В профиле нет проекции и у пространства нет проекции по умолчанию, но ProjEST выбирают.",
        facts=["projection_absent", "no_default_projection"],
        rationale="Нельзя обосновать выбор ProjEST проекцией, которой нет; без проекции OMPL выбрасывает исключение.",
    ),
    _positive(
        "ompl/LazyPRM",
        goal_type="named",
        task="Повторные перемещения по сохранённой карте при дорогих проверках столкновений; сцена стабильна, допустима ленивая проверка рёбер.",
        facts=["repeated_queries", "same_scene", "map_persistence_configured", "lazy_validation_allowed", "scene_stable", "named_goal"],
        rationale="LazyPRM проверяет вершины и рёбра лениво, когда они попадают в путь-кандидат, что уместно при дорогих проверках.",
        basis="heuristic",
    ),
    _negative(
        "ompl/LazyPRM",
        goal_type="pose",
        task="Сцена изменилась, старые проверки рёбер берут без ревалидации, а путь исполняют без проверки.",
        facts=["scene_changed_since_map", "lazy_revalidation_skipped", "execution_before_validation"],
        rationale="LazyPRM проверяет выбранные рёбра лениво, но проверка до исполнения обязательна; старые проверки новой сцены не гарантируют.",
    ),
    _positive(
        "ompl/LazyPRMstar",
        goal_type="pose",
        task="Стабильный стенд: расширять оптимизируемую карту с ленивой проверкой рёбер и сохранять её между запросами.",
        facts=["repeated_queries", "same_scene", "map_persistence_configured", "lazy_validation_allowed", "cost_function_configured"],
        rationale="LazyPRM* сочетает ленивую валидность и асимптотически оптимальное расширение карты на стабильной сцене.",
        basis="heuristic",
    ),
    _negative(
        "ompl/LazyPRMstar",
        goal_type="pose",
        task="Ожидается оптимум при малом пакете и перенос старых проверок в новую сцену.",
        facts=["small_budget_optimum_expected", "scene_changed_since_map", "old_checks_reused", "cost_function_configured"],
        rationale="Нельзя обещать оптимум малого пакета или перенос старых проверок; ленивые проверки обязательны до исполнения.",
    ),
    _positive(
        "ompl/SPARS",
        goal_type="named",
        task="Построить разреженную карту для множества именованных маршрутов с допустимым приближением и осмысленным критерием остановки.",
        facts=["roadmap_needed", "approximate_near_optimal_allowed", "cost_function_configured", "named_goal"],
        rationale="SPARS строит разреженную дорожную карту с асимптотической почти-оптимальностью и критерием остановки.",
    ),
    _negative(
        "ompl/SPARS",
        goal_type="pose",
        task="Требуется точный минимум стоимости, а не приближение, но предлагают SPARS.",
        facts=["exact_minimum_required", "approximation_disallowed"],
        rationale="SPARS не подходит как обещание точного минимума стоимости: качество приближённое в пределах постоянного множителя.",
    ),
    _positive(
        "ompl/SPARStwo",
        goal_type="pose",
        task="Стабильный стенд с повторными запросами; рассмотреть альтернативное построение разреженной карты без плотного графа.",
        facts=["roadmap_needed", "repeated_queries", "alternative_interface_build_needed", "cost_function_configured"],
        rationale="SPARStwo работает через сходную механику с SPARS, но иначе определяет интерфейсы и кратчайшие пути.",
    ),
    _negative(
        "ompl/SPARStwo",
        goal_type="pose",
        task="Без сравнительных данных SPARStwo объявляют лучше SPARS и выбирают только его.",
        facts=["no_comparative_data", "ranking_claim_attempted", "cost_function_configured"],
        rationale="Без сравнительных данных нельзя ранжировать SPARStwo выше SPARS; оба варианта равнозначны без измерения, поэтому предпочтение не определено.",
        expected="no_preference",
        basis=None,
        alternatives=["ompl/SPARS"],
    ),
    _positive(
        "ompl/LazyRRT",
        goal_type="pose",
        task="Разовый поиск деревом; проверка ветвей дорогая, допустимо отложить её до найденного кандидата с последующей проверкой.",
        facts=["single_query", "lazy_validation_allowed", "expensive_branch_checks"],
        rationale="LazyRRT растёт оптимистично и проверяет найденный путь; невалидные сегменты удаляются, поиск продолжается.",
    ),
    _negative(
        "ompl/LazyRRT",
        goal_type="pose",
        task="Кандидат найден, но ветвь исполняют без проверки, считая ленивость отменой проверки.",
        facts=["lazy_candidate_found", "execution_before_validation"],
        rationale="LazyRRT проверяет всю выбранную ветвь; невалидные сегменты удаляются, проверка до исполнения обязательна.",
    ),
    _positive(
        "chomp/CHOMP",
        goal_type="pose",
        task="Уточнить доступную начальную траекторию переноса по гладкости и удалению от препятствий с помощью градиента.",
        facts=["initial_trajectory_available", "cost_model_available", "chomp_pipeline_configured"],
        rationale="CHOMP оптимизирует доступную начальную траекторию по гладкости и препятствиям градиентным методом.",
    ),
    _negative(
        "chomp/CHOMP",
        goal_type="pose",
        task="Нет начальной траектории/инициализации и модели стоимости, но от CHOMP ожидают глобальный оптимум.",
        facts=["initial_trajectory_absent", "cost_model_absent", "global_optimum_expected"],
        rationale="CHOMP требует инициализацию и модель стоимости; локальная оптимизация может попасть в локальный минимум.",
    ),
    _positive(
        "stomp/STOMP",
        goal_type="pose",
        task="Улучшать доступную начальную траекторию случайными возмущениями по сумме штрафов без аналитического градиента.",
        facts=["initial_trajectory_available", "penalty_functions_available", "iteration_budget_available", "stomp_pipeline_configured"],
        rationale="STOMP генерирует случайные возмущения вокруг начальной траектории и сравнивает штрафы без производных.",
    ),
    _negative(
        "stomp/STOMP",
        goal_type="pose",
        task="Нет начальной траектории, штрафы и бюджет итераций не заданы, а пользовательскую функцию стоимости считают доступной через плагин.",
        facts=["initial_trajectory_absent", "penalties_absent", "iteration_budget_absent", "custom_cost_plugin_assumed"],
        rationale="STOMP требует инициализацию, доступные штрафы и бюджет итераций; поддержка пользовательских cost function через MoveIt plugin API не гарантирована.",
    ),
)

ALLOWED_BASIS = ("constraint", "heuristic", "benchmark")
