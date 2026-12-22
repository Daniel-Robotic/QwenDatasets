from __future__ import annotations

import json
from pathlib import Path

import pytest

from qwen_sg.dedup import (
    DedupIndex,
    FixtureEmbedder,
    evaluate_threshold,
    hard_signature,
)
from qwen_sg.models import Case
from qwen_sg.scenarios import _bracket_key_scenario, two_cubes_scenario
from qwen_sg.store import Store


def _case(scenario, *, case_id: str | None = None, group_id: str | None = None, **updates) -> Case:
    case = Case.from_scenario(scenario)
    if case_id is not None:
        updates["case_id"] = case_id
    if group_id is not None:
        updates["group_id"] = group_id
    if updates:
        case = case.model_copy(update=updates)
    return case


def _strict_case() -> Case:
    base = _case(two_cubes_scenario())
    public = base.public.model_copy(
        update={"task": "Подай сначала красный кубик, затем синий."}
    )
    return base.model_copy(update={"case_id": "strict_case", "group_id": "strict_case", "public": public})


def _soft_case() -> Case:
    base = _case(two_cubes_scenario())
    public = base.public.model_copy(
        update={"task": "Желательно сначала красный кубик, затем синий."}
    )

    tech = public.technology.model_copy(
        update={
            "dependencies": [],
            "preferences": ["delivered(red)"],
        }
    )
    public = public.model_copy(update={"technology": tech})
    return base.model_copy(update={"case_id": "soft_case", "group_id": "soft_case", "public": public})


def test_exact_and_semantic_paraphrase_duplicates_inherit_group(tmp_path: Path) -> None:
    base = _case(two_cubes_scenario(), case_id="base", group_id="base")
    exact = base.model_copy(update={"case_id": "exact_copy", "group_id": "exact_copy"})
    paraphrase_public = base.public.model_copy(
        update={"task": "Передай мне красный кубик и синий кубик."}
    )
    paraphrase = base.model_copy(
        update={
            "case_id": "paraphrase",
            "group_id": "paraphrase",
            "public": paraphrase_public,
        }
    )
    index = DedupIndex()
    d1 = index.add_case(base)
    assert d1.status == "new"
    d2 = index.add_case(exact)
    assert d2.status == "duplicate"
    assert d2.reason == "exact_request"
    assert d2.duplicate_of == "base"
    assert d2.group_id == "base"
    d3 = index.add_case(paraphrase)
    assert d3.status == "duplicate"
    assert d3.reason == "semantic_similarity"
    assert d3.duplicate_of == "base"
    assert d3.group_id == "base"
    assert d3.cosine is not None and d3.cosine >= 0.96
    assert d3.fixture is True
    assert d3.vector_source == "fixture"


def test_negation_is_kept_distinct_even_with_similar_text() -> None:
    base = _case(two_cubes_scenario(), case_id="positive", group_id="positive")
    neg_public = base.public.model_copy(
        update={"task": "Не подавай красный кубик, подай синий кубик."}
    )
    neg = base.model_copy(
        update={"case_id": "negative", "group_id": "negative", "public": neg_public}
    )
    assert hard_signature(base) != hard_signature(neg)
    index = DedupIndex()
    assert index.add_case(base).status == "new"
    decision = index.add_case(neg)
    assert decision.status == "distinct"
    assert decision.reason == "negation_diff"
    assert decision.duplicate_of is None
    assert len(index) == 2


def test_hard_strict_order_and_soft_preference_both_kept_distinct() -> None:
    strict = _strict_case()
    soft = _soft_case()
    assert hard_signature(strict) != hard_signature(soft)
    index = DedupIndex()
    assert index.add_case(strict).status == "new"
    decision = index.add_case(soft)
    assert decision.status == "distinct"
    assert decision.reason == "order_diff"
    assert decision.group_id == "strict_case"  # related versions inherit group
    # The soft variant must still be indexed and not deleted by text proximity.
    assert len(index) == 2


def test_continuation_with_occupied_gripper_is_distinct_and_inherits_related_group() -> None:
    from qwen_sg.models import ExecutionState, RobotState

    base = _case(_bracket_key_scenario(), case_id="base", group_id="base")
    continued_public = base.public.model_copy(
        update={
            "task": "Подай мне ручной ключ.",
            "robot": RobotState(tool="gripper", holding=None),
            "execution_state": ExecutionState(
                revision=2,
                achieved=["delivered(bracket)"],
                remaining=["delivered(key)"],
                holding=None,
                tool="gripper",
                facts={"delivered(bracket)": True},
                pending_exit=[],
                replans=0,
            ),
        }
    )
    continued = base.model_copy(
        update={
            "case_id": "continued",
            "group_id": "continued",
            "public": continued_public,
        }
    )
    occupied_public = base.public.model_copy(
        update={
            "task": "Подай мне ручной ключ.",
            "robot": RobotState(tool="gripper", holding="bracket"),
            "execution_state": ExecutionState(
                revision=2,
                achieved=[],
                remaining=["delivered(key)"],
                holding="bracket",
                tool="gripper",
                facts={},
                pending_exit=[],
                replans=0,
            ),
        }
    )
    occupied = base.model_copy(
        update={
            "case_id": "occupied",
            "group_id": "occupied",
            "public": occupied_public,
        }
    )
    assert hard_signature(continued) != hard_signature(occupied)
    index = DedupIndex()
    assert index.add_case(base).status == "new"
    d_cont = index.add_case(continued)
    assert d_cont.status == "distinct"
    assert d_cont.reason in {"state_diff", "structure_diff"}
    assert d_cont.group_id in {"base"}  # related continuation inherits group
    d_occ = index.add_case(occupied)
    assert d_occ.status == "distinct"
    assert d_occ.reason in {"state_diff", "structure_diff"}
    assert len(index) == 3


def test_same_input_different_mandatory_answer_is_quarantined() -> None:
    base = _case(two_cubes_scenario(), case_id="base", group_id="base")
    changed_answer = json.loads(base.answer_json or "{}")
    changed_answer["on_idle"]["wait_ticks"] = 99
    conflict = base.model_copy(
        update={
            "case_id": "conflict",
            "group_id": "conflict",
            "answer_json": json.dumps(changed_answer, sort_keys=True),
        }
    )
    index = DedupIndex()
    assert index.add_case(base).status == "new"
    decision = index.add_case(conflict)
    assert decision.status == "quarantine"
    assert decision.reason == "conflict_same_input_different_answer"
    assert decision.quarantined is True


def test_cross_split_duplicate_is_detected_and_reported(tmp_path: Path) -> None:
    from qwen_sg.split import validate_corpus

    base = _case(two_cubes_scenario(), case_id="a_base", group_id="a_base")
    para_public = base.public.model_copy(
        update={"task": "Передай мне красный кубик и синий кубик."}
    )
    para = base.model_copy(
        update={
            "case_id": "b_para",
            "group_id": "b_para",
            "public": para_public,
        }
    )
    index = DedupIndex()
    index.add_cases([base, para])
    assert index.decisions["b_para"].status == "duplicate"
    # Even if an external assignment tried to split them, validation reports it.
    assignment = {"a_base": "train", "b_para": "test"}
    report = validate_corpus(
        [base, para],
        assignment,
        enforce_quotas=False,
    )
    assert not report.passed
    assert any(
        "duplicate" in error or "cross_split" in error or "semantic" in error
        for error in report.errors
    ), report.errors


def test_batch_index_persistence_restore_and_exact_vs_ann_agreement(tmp_path: Path) -> None:
    db = tmp_path / "dedup.sqlite3"
    store = Store(db)
    try:
        base = _case(two_cubes_scenario(), case_id="base", group_id="base")
        p1 = base.model_copy(
            update={
                "case_id": "p1",
                "group_id": "p1",
                "public": base.public.model_copy(
                    update={"task": "Передай мне красный кубик и синий кубик."}
                ),
            }
        )
        p2 = base.model_copy(
            update={
                "case_id": "p2",
                "group_id": "p2",
                "public": base.public.model_copy(
                    update={"task": "Дай мне красный кубик и синий кубик."}
                ),
            }
        )
        strict = _strict_case()
        index = DedupIndex(store=store, run_id="run-dedup", batch_size=2)
        decisions = index.add_cases([base, p1, p2, strict])
        by_id = {d.case_id: d for d in decisions}
        assert by_id["base"].status == "new"
        assert by_id["p1"].status == "duplicate"
        assert by_id["p2"].status == "duplicate"
        assert by_id["strict_case"].status in {"new", "distinct"}
        assert len(index) == 2
        assert index.vector_source == "fixture"
        assert index.fixture is True
        rows = store.dedup_vectors_for_run("run-dedup")
        assert len(rows) == len(index)
        assert all(row["vector_source"] == "fixture" for row in rows)
        assert all(row["threshold"] == pytest.approx(index.threshold) for row in rows)

        # Exact search vs ANN/exact backend agree on a small sample.
        query = index.entries["base"].vector
        exact = index.exact_search(query, k=2)
        approx = index.search(query, k=2)
        assert [cid for cid, _ in exact] == [cid for cid, _ in approx]
        assert index.verify_recall([query]) == pytest.approx(1.0)
        assert index.ann_backend in {"hnswlib", "exact"}

        # Restore from persisted vectors; duplicate detection survives restart.
        restored = DedupIndex(store=store, run_id="run-dedup", batch_size=2)
        restored.restore_from_store()
        assert len(restored) == len(index)
        again = restored.add_case(p1)
        assert again.status == "duplicate"
        assert again.duplicate_of == "base"
        # Index restoration does not download weights and marks fixture source.
        assert restored.fixture is True
    finally:
        store.close()


def test_fixture_embedder_and_threshold_quality_are_explicitly_marked() -> None:
    embedder = FixtureEmbedder()
    assert embedder.source == "fixture"
    assert embedder.fixture is True
    assert embedder.model_hash
    v1 = embedder.embed("Подай мне красный кубик.")
    v2 = embedder.embed("Передай мне красный кубик.")
    v3 = embedder.embed("Положи синюю крышку на площадку.")
    from qwen_sg.dedup import cosine_similarity

    assert cosine_similarity(v1, v2) > 0.96
    assert cosine_similarity(v1, v3) < 0.5
    pairs = [
        ("Подай мне красный кубик.", "Передай мне красный кубик.", True),
        ("Подай мне красный кубик.", "Положи синюю крышку на площадку.", False),
        ("Подай мне синий кубик.", "Подай мне синий кубик.", True),
        ("Подай мне синий кубик.", "Не подавай синий кубик.", False),
    ]
    quality = evaluate_threshold(embedder, pairs, threshold=0.9)
    assert quality["precision"] == pytest.approx(1.0)
    assert quality["recall"] == pytest.approx(1.0)
    assert quality["fixture"] is True
    assert "not" in quality["interpretation"].lower()
