from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from sg2_corpus_support import catalog, registry
from sg2_phase3b_support import (
    all_steps,
    answer_dict,
    dump_answer,
    first_move_step,
    get_test_cases,
    load_cases,
    pick_case,
    reference_records,
    write_predictions,
)

from qwen_sg.compile import compile_program
from qwen_sg.models import parse_answer
from qwen_sg.sg2_evaluate import (
    EvaluationError,
    _compare_recipe,
    _reference_info,
    evaluate_sg2,
)
from qwen_sg.sg2_traces import (
    build_required_traces,
    run_materialized_trace,
)
from qwen_sg.store import Store
from qwen_sg.variants import THINK_CLOSE, THINK_OPEN


def _mutated_records(
    cases: list,
    target_id: str,
    content: str,
    *,
    variant: str = "direct",
) -> dict[str, str]:
    records = reference_records(cases, variant)
    records[target_id] = content
    return records


def test_sg2_evaluate_reference_100pct_variants_features_and_author_independence(
    sg2_pilot_session: dict, tmp_path: Path
) -> None:
    db = sg2_pilot_session["db"]
    run_id = sg2_pilot_session["run_id"]
    cfg = sg2_pilot_session["config"]
    cases = get_test_cases(db, run_id, cfg)
    assert len(cases) == 12
    direct_path = write_predictions(
        tmp_path / "direct.jsonl", reference_records(cases, "direct")
    )
    direct = evaluate_sg2(run_id, direct_path, database_path=db)
    assert direct.version == "sg2-eval-1"
    assert direct.contract_version == "sg-2"
    assert direct.variant == "direct"
    assert direct.total_test_cases == 12
    assert direct.correct == 12
    assert direct.accuracy.numerator == 12
    assert direct.accuracy.denominator == 12
    assert direct.accuracy.percentage == 100.0
    assert direct.fully_passed.numerator == 12
    assert direct.missing == 0
    assert direct.format_errors == 0
    assert direct.prefix_errors == 0
    assert direct.block_violations == 0
    assert direct.leaks == 0
    assert direct.leak_free is True
    assert direct.forbidden_transitions == 0
    assert direct.physical_feasibility == "not_evaluated"
    assert direct.coverage == "partial"
    assert direct.gaps_count == 26
    assert direct.profile_hash == registry().hash
    assert direct.binding_status == "binding_unverified"
    # All applicable features pass exactly (numerator == denominator > 0);
    # features with no applicable test case are explicit N/A (null %).
    assert direct.features
    for name, score in direct.features.items():
        if score.denominator > 0:
            assert score.numerator == score.denominator, (name, score)
            assert score.percentage == 100.0
        else:
            assert score.percentage is None, (name, score)
    assert direct.features["segments"].denominator == 0
    assert direct.features["segments"].percentage is None
    assert direct.features["traces.servo_ttl_expiry"].denominator == 0
    assert direct.features["traces.servo_ttl_expiry"].percentage is None
    assert direct.features["traces.grasp_confirmation_missing"].denominator == 6
    assert direct.features["traces.receiver_not_ready"].denominator == 4
    assert direct.features["traces.comparison_candidate_failure"].denominator == 2
    assert set(direct.by_status) == {"ready", "blocked", "clarification_required"}
    assert direct.by_status["ready"].total_cases == 8
    assert direct.by_status["blocked"].correct == 2
    assert direct.by_family
    assert direct.by_structure
    assert set(direct.by_variant) == {"direct"}
    assert "not Qwen model quality" in direct.quality_interpretation
    # Every case lists required traces and inapplicable reason metadata.
    ready_results = [case for case in direct.cases if case.expected_status == "ready"]
    for result in ready_results:
        assert "nominal" in result.required_trace_ids
        assert result.required_traces_ok
        assert result.inapplicable_traces
        assert all(
            isinstance(reason, str) and reason
            for reason in result.inapplicable_traces.values()
        )
        assert all(outcome.passed for outcome in result.trace_outcomes)
    # Reasoning variant with the exact pair prefix is also perfect.
    reasoning_path = write_predictions(
        tmp_path / "reasoning.jsonl", reference_records(cases, "reasoning")
    )
    reasoning = evaluate_sg2(
        run_id, reasoning_path, database_path=db, variant="reasoning"
    )
    assert reasoning.variant == "reasoning"
    assert reasoning.correct == 12
    assert reasoning.features["prefix"].numerator == 12
    assert reasoning.features["prefix"].denominator == 12
    assert set(reasoning.by_variant) == {"reasoning"}
    # The evaluator is independent from author-provided task names: one
    # renamed task id still compiles to the same recipe semantics and passes.
    target = pick_case(cases, status="ready", family="simple_placement")
    answer = answer_dict(target)
    old_id = answer["tasks"][0]["id"]
    answer["tasks"][0]["id"] = "renamed_task_alias"
    for task in answer["tasks"]:
        task["after"] = [
            "renamed_task_alias" if dep == old_id else dep
            for dep in task.get("after", [])
        ]
    mutated = _mutated_records(
        cases, target.case_id, dump_answer(answer), variant="direct"
    )
    alt_path = write_predictions(tmp_path / "alt.jsonl", mutated)
    alt_report = evaluate_sg2(run_id, alt_path, database_path=db)
    assert alt_report.correct == 12, [
        (c.case_id, c.errors) for c in alt_report.cases if not c.correct
    ]


def test_sg2_evaluate_missing_format_prefix_extra_ids_and_zero_denominator(
    sg2_pilot_session: dict, tmp_path: Path
) -> None:
    db = sg2_pilot_session["db"]
    run_id = sg2_pilot_session["run_id"]
    cfg = sg2_pilot_session["config"]
    cases = get_test_cases(db, run_id, cfg)
    target = cases[0]
    base = reference_records(cases, "direct")

    # Missing prediction stays in the denominator.
    missing = dict(base)
    missing.pop(target.case_id)
    report = evaluate_sg2(
        run_id,
        write_predictions(tmp_path / "missing.jsonl", missing),
        database_path=db,
    )
    assert report.total_test_cases == 12
    assert report.missing == 1
    assert report.correct == 11
    assert report.accuracy.percentage == pytest.approx(91.6667, abs=0.001)
    assert report.features["format"].numerator == 11
    assert report.features["format"].denominator == 12
    assert any(case.missing for case in report.cases)

    # Format error (bad JSON / non-canonical direct content).
    bad = dict(base)
    bad[target.case_id] = "not json at all"
    report_format = evaluate_sg2(
        run_id,
        write_predictions(tmp_path / "bad.jsonl", bad),
        database_path=db,
    )
    assert report_format.format_errors == 1
    assert report_format.correct == 11
    assert report_format.format_error_rate.numerator == 1
    assert report_format.format_error_rate.denominator == 12
    assert report_format.features["format"].numerator == 11
    bad_case = next(c for c in report_format.cases if c.case_id == target.case_id)
    assert bad_case.format_error is True
    assert bad_case.errors and bad_case.errors[0].startswith("format_error:")

    # Reasoning prefix error is reported separately from schema errors.
    reasoning = reference_records(cases, "reasoning")
    reasoning[target.case_id] = reasoning[target.case_id].replace(
        THINK_OPEN + "\n", "", 1
    )
    report_prefix = evaluate_sg2(
        run_id,
        write_predictions(tmp_path / "prefix.jsonl", reasoning),
        database_path=db,
        variant="reasoning",
    )
    assert report_prefix.prefix_errors == 1
    assert report_prefix.format_errors == 1
    assert report_prefix.correct == 11
    assert report_prefix.features["prefix"].numerator == 11
    assert report_prefix.features["prefix"].denominator == 12
    prefix_case = next(
        c for c in report_prefix.cases if c.case_id == target.case_id
    )
    assert prefix_case.prefix_error is True
    assert any("prefix_error:" in err for err in prefix_case.errors)

    # Unknown/extra and duplicate ids stay visible but do not change the
    # closed-test denominator or silently replace test rows.
    extra_records = [
        {"case_id": cid, "content": content}
        for cid, content in sorted(base.items())
    ]
    extra_records.append(
        {"case_id": "unknown_extra_case_999", "content": target.answer_json}
    )
    extra_records.append(
        {"case_id": cases[1].case_id, "content": cases[1].answer_json}
    )
    report_extra = evaluate_sg2(
        run_id,
        write_predictions(tmp_path / "extra.jsonl", extra_records),
        database_path=db,
    )
    assert report_extra.extra_prediction_ids == ["unknown_extra_case_999"]
    assert report_extra.extra_prediction_count == 1
    assert report_extra.duplicate_prediction_ids == 1
    assert report_extra.predictions_received == 13
    assert report_extra.test_predictions_received == 12
    assert report_extra.correct == 12
    assert report_extra.accuracy.denominator == 12

    # Zero denominator: no content present -> prefix / traces are N/A (null).
    empty_path = write_predictions(tmp_path / "empty.jsonl", {})
    report_empty = evaluate_sg2(run_id, empty_path, database_path=db)
    assert report_empty.missing == 12
    assert report_empty.correct == 0
    assert report_empty.format_errors == 0
    for name in (
        "prefix",
        "segments",
        "traces.servo_ttl_expiry",
        "traces.tool_change_saved_path",
    ):
        score = report_empty.features[name]
        assert score.denominator == 0, (name, score)
        assert score.numerator == 0
        assert score.percentage is None


def test_sg2_evaluate_wrong_pair_second_step_goal_segments_and_order(
    sg2_pilot_session: dict, tmp_path: Path
) -> None:
    db = sg2_pilot_session["db"]
    run_id = sg2_pilot_session["run_id"]
    cfg = sg2_pilot_session["config"]
    cases = get_test_cases(db, run_id, cfg)

    # Wrong pair/pipeline on the first planning step.
    linear = next(
        case
        for case in cases
        if case.meta.get("requirement") == "strict_linear"
    )
    wrong_pair = answer_dict(linear)
    first_move_step(wrong_pair)["motion"][0]["planner"] = "PTP"
    report_pair = evaluate_sg2(
        run_id,
        write_predictions(
            tmp_path / "pair.jsonl",
            _mutated_records(cases, linear.case_id, dump_answer(wrong_pair)),
        ),
        database_path=db,
    )
    result = next(c for c in report_pair.cases if c.case_id == linear.case_id)
    assert report_pair.correct == 11
    assert result.correct is False
    assert result.goals_ok is True  # final goal coincidentally still matches
    assert result.pipeline_planner_ok is False
    assert any(
        "step=1" in err and "pipeline_planner_mismatch" in err
        for err in result.errors
    ), result.errors
    assert report_pair.features["pipeline_planner"].numerator == 7

    # Error after the first step: first LIN correct, second motion step LIN
    # replaced by PTP.  The whole case fails despite the matching final goal.
    second = answer_dict(linear)
    motion_steps = [step for step in all_steps(second) if step.get("motion")]
    assert len(motion_steps) >= 2
    assert motion_steps[0]["motion"][0]["planner"] == "LIN"
    assert motion_steps[1]["motion"][0]["planner"] == "LIN"
    motion_steps[1]["motion"][0]["planner"] = "PTP"
    report_second = evaluate_sg2(
        run_id,
        write_predictions(
            tmp_path / "second.jsonl",
            _mutated_records(cases, linear.case_id, dump_answer(second)),
        ),
        database_path=db,
    )
    second_result = next(
        c for c in report_second.cases if c.case_id == linear.case_id
    )
    assert second_result.correct is False
    assert second_result.goals_ok is True
    assert second_result.first_failure_step == 2
    assert any(
        "step=2" in err
        and "expected=LIN" in err
        and "got=PTP" in err
        for err in second_result.errors
    ), second_result.errors

    # Wrong final goals (goal expression changed consistently in tasks).
    ready = pick_case(cases, status="ready", family="handover")
    item = (ready.meta.get("meta") or {}).get("item") or ready.meta.get("item")
    assert item
    original_goal = f"delivered({item})"
    assert original_goal in ready.answer_json
    wrong_goal = json.loads(
        ready.answer_json.replace(original_goal, "available(station)")
    )
    assert wrong_goal["goals"] != json.loads(ready.answer_json)["goals"]
    report_goal = evaluate_sg2(
        run_id,
        write_predictions(
            tmp_path / "goal.jsonl",
            _mutated_records(cases, ready.case_id, dump_answer(wrong_goal)),
        ),
        database_path=db,
    )
    goal_result = next(
        c for c in report_goal.cases if c.case_id == ready.case_id
    )
    assert goal_result.correct is False
    assert goal_result.goals_ok is False
    assert any("goal_mismatch" in err for err in goal_result.errors)

    # Starting the next fixed action before the planned motion was executed
    # (the HTTP 202 acceptance alone never implies execution effects).
    handover = pick_case(cases, status="ready", family="handover")
    swapped = answer_dict(handover)
    steps = swapped["tasks"][0]["steps"]
    close_index = next(
        index for index, step in enumerate(steps) if step["action"] == "close_gripper"
    )
    steps.insert(0, steps.pop(close_index))
    report_order = evaluate_sg2(
        run_id,
        write_predictions(
            tmp_path / "order.jsonl",
            _mutated_records(cases, handover.case_id, dump_answer(swapped)),
        ),
        database_path=db,
    )
    order_result = next(
        c for c in report_order.cases if c.case_id == handover.case_id
    )
    assert order_result.correct is False
    assert order_result.order_conditions_ok is False
    assert any(
        "stage_order_mismatch" in err and "step=1" in err
        for err in order_result.errors
    ), order_result.errors

    # Segment-level error: second segment LIN -> PTP in an allowed cycle of a
    # sequence recipe (checked via the same recipe comparison used by eval).
    db_cases = load_cases(db, run_id)
    sequence_case = next(
        case
        for case in db_cases
        if case.meta.get("requirement") == "single_cycle"
    )
    reference = _reference_info(
        sequence_case, catalog=catalog(), registry=registry()
    )
    assert reference.program is not None
    mutated_answer = answer_dict(sequence_case)
    sequence_step = next(
        step
        for task in mutated_answer["tasks"]
        for step in task["steps"]
        if step.get("motion")
        and step["motion"][0].get("goal_type") == "sequence"
    )
    segments = sequence_step["motion"][0]["segments"]
    assert [segment["motion"] for segment in segments] == ["ptp", "lin", "circ"]
    segments[1]["motion"] = "ptp"
    predicted_program = compile_program(
        parse_answer(dump_answer(mutated_answer)),
        sequence_case.public,
        catalog(),
        registry=registry(),
    )
    from qwen_sg.sg2_evaluate import Sg2CaseResult, _case_structure

    segment_result = Sg2CaseResult(
        case_id=sequence_case.case_id,
        family=sequence_case.family,
        expected_status=sequence_case.status,
        structure=_case_structure(sequence_case),
        variant="direct",
        parse_ok=True,
        status_ok=True,
        structure_ok=True,
        action_validity_ok=True,
        order_conditions_ok=True,
        goal_types_ok=True,
        pipeline_planner_ok=True,
        references_ok=True,
        profile_ok=True,
        segments_ok=True,
        goals_ok=True,
        special_modes_ok=True,
        no_forbidden_effects_ok=True,
        required_traces_ok=True,
    )
    specs = build_required_traces(
        reference.program,
        public=sequence_case.public,
        meta=dict(sequence_case.meta or {}),
        catalog=catalog(),
        predicted_program=predicted_program,
    )
    nominal_spec = next(spec for spec in specs if spec.id == "nominal")
    nominal_result = run_materialized_trace(
        nominal_spec,
        program=predicted_program,
        public=sequence_case.public,
        catalog=catalog(),
        runtime_facts=(sequence_case.meta or {}).get("runtime_facts"),
    )
    _compare_recipe(
        segment_result,
        reference=reference,
        predicted=predicted_program,
        predicted_nominal=nominal_result.trace,
        case=sequence_case,
    )
    assert segment_result.segments_ok is False
    assert segment_result.correct is False
    assert any(
        "segment_mismatch" in err
        and "segments[1].motion" in err
        and "expected=lin" in err
        and "got=ptp" in err
        for err in segment_result.errors
    ), segment_result.errors


def test_sg2_evaluate_wrong_status_block_violations_leaks_and_clarification(
    sg2_pilot_session: dict, tmp_path: Path
) -> None:
    db = sg2_pilot_session["db"]
    run_id = sg2_pilot_session["run_id"]
    cfg = sg2_pilot_session["config"]
    cases = get_test_cases(db, run_id, cfg)
    ready = pick_case(cases, status="ready")
    blocked = pick_case(cases, status="blocked")
    clarification = pick_case(cases, status="clarification_required")

    # Expected blocked answered with an executable program => block violation.
    base = reference_records(cases, "direct")
    base[blocked.case_id] = ready.answer_json
    report_block = evaluate_sg2(
        run_id,
        write_predictions(tmp_path / "block.jsonl", base),
        database_path=db,
    )
    blocked_result = next(
        c for c in report_block.cases if c.case_id == blocked.case_id
    )
    assert blocked_result.correct is False
    assert blocked_result.block_violation is True
    assert blocked_result.status_ok is False
    assert report_block.block_violations == 1
    assert report_block.forbidden_transitions >= 1
    assert report_block.features["blocks"].numerator == 11
    assert report_block.features["blocked_basis"].numerator == 1

    # Expected ready answered with blocked status: wrong status, no false pass.
    base = reference_records(cases, "direct")
    base[ready.case_id] = blocked.answer_json
    report_status = evaluate_sg2(
        run_id,
        write_predictions(tmp_path / "status.jsonl", base),
        database_path=db,
    )
    ready_result = next(
        c for c in report_status.cases if c.case_id == ready.case_id
    )
    assert ready_result.correct is False
    assert ready_result.status_ok is False
    assert any("status_mismatch" in err for err in ready_result.errors)

    # Wrong blocked evidence basis is checked independently.
    bad_blocked = answer_dict(blocked)
    bad_blocked["evidence"] = [f"operation_unavailable(fake_{blocked.case_id})"]
    base = reference_records(cases, "direct")
    base[blocked.case_id] = dump_answer(bad_blocked)
    report_basis = evaluate_sg2(
        run_id,
        write_predictions(tmp_path / "basis.jsonl", base),
        database_path=db,
    )
    basis_result = next(
        c for c in report_basis.cases if c.case_id == blocked.case_id
    )
    assert basis_result.correct is False
    assert basis_result.blocked_basis_ok is False
    assert any("blocked_evidence_mismatch" in err for err in basis_result.errors)

    # Wrong clarification missing field basis.
    bad_clar = answer_dict(clarification)
    bad_clar["missing"] = ["wrong_missing_item"]
    base = reference_records(cases, "direct")
    base[clarification.case_id] = dump_answer(bad_clar)
    report_clar = evaluate_sg2(
        run_id,
        write_predictions(tmp_path / "clar.jsonl", base),
        database_path=db,
    )
    clar_result = next(
        c for c in report_clar.cases if c.case_id == clarification.case_id
    )
    assert clar_result.correct is False
    assert clar_result.clarification_basis_ok is False
    assert any(
        "clarification_missing_mismatch" in err for err in clar_result.errors
    )

    # Hidden event/geometry leak in a reasoning rationale is a leak.
    reasoning = reference_records(cases, "reasoning")
    leaked_answer = reasoning[ready.case_id]
    head, rest = leaked_answer.split("\n", 1)
    tail = rest.split(THINK_CLOSE, 1)[1]
    reasoning[ready.case_id] = (
        head
        + "\nПрограмма знает будущее событие отказа и координаты трассы.\n"
        + THINK_CLOSE
        + tail
    )
    report_leak = evaluate_sg2(
        run_id,
        write_predictions(tmp_path / "leak.jsonl", reasoning),
        database_path=db,
        variant="reasoning",
    )
    assert report_leak.leaks == 1
    assert report_leak.leak_free is False
    assert report_leak.correct == 11
    leak_result = next(
        c for c in report_leak.cases if c.case_id == ready.case_id
    )
    assert leak_result.leaks is True
    assert leak_result.correct is False
    assert any("leak" in err for err in leak_result.errors)


def test_sg2_evaluate_does_not_drop_mandatory_trial_when_stage_missing(
    sg2_pilot_session: dict,
) -> None:
    db = sg2_pilot_session["db"]
    run_id = sg2_pilot_session["run_id"]
    cases = load_cases(db, run_id)
    trajectory_case = next(
        case
        for case in cases
        if case.decision == "accepted"
        and case.status == "ready"
        and case.meta.get("requirement") == "trajectory"
    )
    reference = _reference_info(
        trajectory_case, catalog=catalog(), registry=registry()
    )
    assert reference.program is not None
    # Strip the trajectory_execute stage from the predicted program copy; the
    # evaluator must report the missing mandatory stage, not skip the trial.
    predicted = copy.deepcopy(reference.program)
    task = predicted.tasks[0]
    removed = False
    for index, stage in enumerate(task.stages):
        if stage.action == "trajectory_execute":
            task.stages.pop(index)
            removed = True
            break
    assert removed
    specs = build_required_traces(
        reference.program,
        public=trajectory_case.public,
        meta=dict(trajectory_case.meta or {}),
        catalog=catalog(),
        predicted_program=predicted,
    )
    tool_change = next(
        spec for spec in specs if spec.id == "tool_change_saved_path"
    )
    outcome = run_materialized_trace(
        tool_change,
        program=predicted,
        public=trajectory_case.public,
        catalog=catalog(),
        runtime_facts=(trajectory_case.meta or {}).get("runtime_facts"),
    )
    assert outcome.passed is False
    assert any(
        "missing_required_stage:tool_change_saved_path:trajectory_execute"
        in err
        for err in outcome.errors
    ), outcome.errors
    # Mandatory trials remain listed as applicable even when missing stage.
    nominal = next(spec for spec in specs if spec.id == "nominal")
    assert nominal.applicable is True


def test_sg2_compare_direct_and_reasoning_pairs(
    sg2_pilot_session: dict, tmp_path: Path
) -> None:
    from qwen_sg.evaluate import compare

    db = sg2_pilot_session["db"]
    run_id = sg2_pilot_session["run_id"]
    cfg = sg2_pilot_session["config"]
    cases = get_test_cases(db, run_id, cfg)
    direct = write_predictions(
        tmp_path / "compare_direct.jsonl", reference_records(cases, "direct")
    )
    reasoning = write_predictions(
        tmp_path / "compare_reasoning.jsonl", reference_records(cases, "reasoning")
    )
    report = compare(
        run_id,
        direct,
        reasoning,
        database_path=db,
        variant_a="direct",
        variant_b="reasoning",
    )
    assert report.version == "compare-1"
    assert report.total_test_cases == 12
    assert report.matching_programs == 12
    assert report.program_mismatch_cases == []
    assert report.broken_cases_a == []
    assert report.broken_cases_b == []
    assert report.correct_a == report.correct_b == 12
    assert report.accuracy_a.percentage == 100.0
    assert report.accuracy_b.percentage == 100.0
    assert report.format_errors_a == 0
    assert report.format_errors_b == 0
    assert report.prefix_errors_a == 0
    assert report.prefix_errors_b == 0
    assert report.metrics_a["traces.nominal"].percentage == 100.0


def test_sg2_evaluate_cli_and_mixed_run_refusal(
    sg2_pilot_session: dict, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from typer.testing import CliRunner

    from qwen_sg.cli import app

    db = sg2_pilot_session["db"]
    run_id = sg2_pilot_session["run_id"]
    cfg = sg2_pilot_session["config"]
    cases = get_test_cases(db, run_id, cfg)
    path = write_predictions(
        tmp_path / "pred.jsonl", reference_records(cases, "direct")
    )
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "evaluate",
            "--run-id",
            run_id,
            "--predictions",
            str(path),
            "--database",
            db,
            "--variant",
            "direct",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["version"] == "sg2-eval-1"
    assert payload["contract_version"] == "sg-2"
    assert payload["correct"] == 12
    assert payload["accuracy"]["percentage"] == 100.0
    assert payload["features"]["traces.servo_ttl_expiry"]["percentage"] is None
    assert payload["block_violations"] == 0
    assert payload["leaks"] == 0
    # Wrong profile/version in a stored case is refused, not scored.
    from conftest import copy_sqlite

    bad_db = copy_sqlite(db, tmp_path / "mixed.sqlite3")
    store = Store(bad_db)
    try:
        row = store.get_case(run_id, cases[0].case_id)
        assert row is not None
        with store._write():
            store._conn.execute(
                "UPDATE cases SET profile_hash=? WHERE run_id=? AND case_id=?",
                ("sha256:" + "0" * 64, run_id, cases[0].case_id),
            )
    finally:
        store.close()
    with pytest.raises(EvaluationError, match="profile_mismatch"):
        evaluate_sg2(run_id, path, database_path=bad_db)
