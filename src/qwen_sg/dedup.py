"""Exact, structural and local-vector semantic uniqueness index.

Design §5:
1. SHA-256 of the canonical public request;
2. structural signature of hidden obligations, roles, dependencies,
   permissions, tools and initial state;
3. local normalized vectors of task text with short role descriptions,
   optional HNSW/ANN when ``hnswlib`` is installed, mandatory cosine
   recomputation and exact search verification.

When real embedding weights/dependencies are unavailable the deterministic
offline FixtureEmbedder is used and every entry is explicitly marked as
``fixture``: fixture vectors verify the pipeline, never model quality.
No weights are downloaded automatically.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from qwen_sg.config import DedupConfig
from qwen_sg.llm.base import canonical_json
from qwen_sg.models import Case, StrictModel

_TOKEN_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9]+")
_NEGATION_MARKERS = {"не", "без", "кроме", "нельзя", "запрещено", "исключая"}
_STRICT_CUES = ("сначала", "затем", "потом", "строго", "по порядку", "сперва")
_SOFT_CUES = ("желательно", "предпочтительно", "лучше", "по возможности", "начни с")

_SYNONYMS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("пода", "переда", "дай", "отда", "принес", "выда", "вруч"), "deliver"),
    (("полож", "установ", "уклад", "постав", "размест"), "place"),
    (("возьм", "схват", "захват", "бер"), "take"),
    (("сначал", "сперва", "в первую очередь"), "order_first"),
    (("затем", "потом", "после"), "order_next"),
    (("желател", "предпочтител", "лучше"), "prefer"),
    (("красн",), "red"),
    (("син",), "blue"),
    (("зелен", "зелён"), "green"),
    (("желт", "жёлт"), "yellow"),
    (("бел",), "white"),
    (("черн", "чёрн"), "black"),
    (("маркер",), "marker"),
    (("сканер",), "scanner"),
    (("дозатор",), "dispenser"),
    (("кубик",), "cube"),
    (("ключ",), "key"),
    (("кронштейн",), "bracket"),
    (("пластин",), "plate"),
    (("панел",), "panel"),
    (("мест", "гнезд", "площадк", "лоток", "зон"), "seat"),
)
_STOPWORDS = {
    "мне",
    "и",
    "на",
    "в",
    "во",
    "с",
    "со",
    "по",
    "а",
    "но",
    "для",
    "от",
    "до",
    "этот",
    "эту",
    "это",
    "начни",
    "начнем",
    "начнемте",
    "если",
    "к",
    "ко",
    "нему",
    "ней",
    "есть",
    "доступ",
    "доступа",
    "правый",
    "правую",
    "пожалуйста",
    "the",
    "a",
    "an",
    "to",
    "of",
}


def _normalize_text(text: str) -> str:
    return text.casefold().replace("ё", "е")


def _words(text: str) -> list[str]:
    return _TOKEN_RE.findall(_normalize_text(text))


def _semantic_token(word: str) -> str | None:
    if word in _STOPWORDS:
        return None
    stem = word[:5]
    for prefixes, mapped in _SYNONYMS:
        if any(stem.startswith(prefix) or word.startswith(prefix) for prefix in prefixes):
            return mapped
    if len(word) > 4:
        return word[:4]
    return word


def _semantic_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    for word in _words(text):
        token = _semantic_token(word)
        if token is not None:
            tokens.append(token)
    return tokens


def _semantic_features(text: str) -> list[str]:
    tokens = _semantic_tokens(text)
    features = [f"u:{token}" for token in tokens]
    for left, right in itertools.pairwise(tokens):
        features.append(f"b:{left}:{right}")
    return features


def _semantic_key_for_text(text: str) -> str:
    """Coarse deterministic blocking key for high-similarity candidates.

    Words are normalized to the same semantic stems as the fixture embedder;
    negation markers are dropped so strict/soft/negated variants still meet
    in the candidate bucket and are then compared by exact cosine and hard
    structural signature.  This is a blocking heuristic, not proof of absent
    semantic duplicates.
    """
    tokens = sorted(
        set(_semantic_tokens(text)) - set(_NEGATION_MARKERS)
    )
    return hashlib.sha256("\0".join(tokens).encode("utf-8")).hexdigest()


def _semantic_key_for_case(case: Case) -> str:
    text = f"{case.public.task} {' '.join(sorted(_id_roles(case).values()))}"
    return _semantic_key_for_text(text)


class Embedder(Protocol):
    dim: int
    source: str
    fixture: bool
    model_hash: str

    def embed(self, text: str) -> list[float]: ...

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]: ...


class FixtureEmbedder:
    """Deterministic local offline hashing embedder (explicit fixture)."""

    dim = 64
    source = "fixture"
    fixture = True
    model_hash = hashlib.sha256(b"qwen-sg-fixture-embedder-v1:64").hexdigest()

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        features = sorted(set(_semantic_features(text)))
        if not features:
            features = ["u:empty"]
        for feature in features:
            weight = 1.0 if feature.startswith("u:") else 0.35
            digest = hashlib.sha256(feature.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[idx] += sign * weight
        norm = math.sqrt(sum(value * value for value in vector))
        if norm <= 0:
            return vector
        return [value / norm for value in vector]

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]


class LocalSentenceTransformerEmbedder:
    """Optional real local embedder; never downloads weights."""

    def __init__(self, model_path: Path, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer  # type: ignore

        self.model_path = Path(model_path)
        self._model = SentenceTransformer(
            str(self.model_path),
            local_files_only=True,
            device="cpu",
        )
        probe = self._model.encode(["probe"], normalize_embeddings=True)
        self.dim = len(probe[0])
        self.source = "local_model"
        self.fixture = False
        digest = hashlib.sha256()
        digest.update(model_name.encode("utf-8"))
        digest.update(b"\0")
        for path in sorted(self.model_path.rglob("*")):
            if path.is_file():
                stat = path.stat()
                digest.update(str(path.relative_to(self.model_path)).encode("utf-8"))
                digest.update(f":{stat.st_size}".encode("ascii"))
        self.model_hash = digest.hexdigest()

    def embed(self, text: str) -> list[float]:
        return [float(v) for v in self._model.encode([text], normalize_embeddings=True)[0]]

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        encoded = self._model.encode(list(texts), normalize_embeddings=True)
        return [[float(v) for v in row] for row in encoded]


def build_embedder(
    dedup_config: DedupConfig | None,
) -> tuple[Embedder, dict[str, Any]]:
    """Select real local embedder only when weights/deps exist locally."""
    info: dict[str, Any] = {
        "configured_model": dedup_config.model if dedup_config else "fixture-hash-v1",
        "source": "fixture",
        "fixture": True,
        "fallback_reason": None,
    }
    if dedup_config is not None and not dedup_config.model.startswith("fixture"):
        path = Path(dedup_config.model_path) if dedup_config.model_path else None
        if path is None or not path.exists():
            info["fallback_reason"] = "local_model_path_missing_no_download"
            return FixtureEmbedder(), info
        try:
            embedder = LocalSentenceTransformerEmbedder(path, dedup_config.model)
            info.update(
                {
                    "source": embedder.source,
                    "fixture": False,
                    "fallback_reason": None,
                    "model_hash": embedder.model_hash,
                }
            )
            return embedder, info
        except Exception as exc:  # noqa: BLE001
            info["fallback_reason"] = f"local_embedder_unavailable:{type(exc).__name__}"
            return FixtureEmbedder(), info
    return FixtureEmbedder(), info


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    norm_l = math.sqrt(sum(a * a for a in left))
    norm_r = math.sqrt(sum(b * b for b in right))
    if norm_l <= 0 or norm_r <= 0:
        return 0.0
    return dot / (norm_l * norm_r)


# --------------------------------------------------------------- signatures
def canonical_request_hash(case: Case) -> str:
    """SHA-256 of canonical rendered public request messages."""
    from qwen_sg.split import context_hash

    return context_hash(case)


def _answer_fingerprint(case: Case) -> str:
    raw = case.answer_json or case.program_json or ""
    try:
        parsed = json.loads(raw)
        raw = canonical_json(parsed)
    except (TypeError, ValueError):
        pass
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _answer_data(case: Case) -> dict[str, Any]:
    raw = case.answer_json or case.program_json or ""
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except (TypeError, ValueError):
        return {}


def _normalize_predicate_text(text: str, id_roles: Mapping[str, str]) -> str:
    from qwen_sg.predicates import PredicateError, parse_predicate

    try:
        call = parse_predicate(str(text))
    except PredicateError:
        return str(text)
    args: list[str] = []
    for arg in call.args:
        token = str(getattr(arg, "value", getattr(arg, "raw", arg)))
        args.append(id_roles.get(token, token))
    return f"{call.name}({','.join(args)})"


def _id_roles(case: Case) -> dict[str, str]:
    roles: dict[str, str] = {}
    for obj in case.public.objects:
        color = _normalize_text(obj.color).strip() if obj.color else ""
        roles[obj.id] = f"{obj.type}:{color}" if color else obj.type
    return roles


def _negation_info(task: str) -> tuple[bool, list[str]]:
    words = _words(task)
    negated: list[str] = []
    found = False
    for index, word in enumerate(words):
        if word in _NEGATION_MARKERS:
            found = True
            following = words[index + 1 : index + 4]
            negated.extend(
                token for token in (_semantic_token(w) for w in following) if token
            )
    return found, sorted(set(negated))


def _order_mode(case: Case, normalized_task: str) -> str:
    if case.public.technology.dependencies:
        return "strict"
    strict = any(cue in normalized_task for cue in _STRICT_CUES)
    soft = any(cue in normalized_task for cue in _SOFT_CUES)
    if strict and not soft:
        return "strict"
    if case.public.technology.preferences or soft:
        return "soft"
    return "none"


def hard_components(case: Case) -> dict[str, Any]:
    roles = _id_roles(case)
    public = case.public
    normalized_task = _normalize_text(public.task)
    deps = sorted(
        (
            _normalize_predicate_text(dep.before, roles),
            _normalize_predicate_text(dep.after, roles),
        )
        for dep in public.technology.dependencies
    )
    prefs = sorted(
        _normalize_predicate_text(item, roles)
        for item in public.technology.preferences
    )
    requires = sorted(
        _normalize_predicate_text(item, roles)
        for item in public.technology.requires
    )
    goals = sorted(
        _normalize_predicate_text(goal, roles)
        for goal in (_answer_data(case).get("goals") or [])
    )
    meta = case.meta or {}
    required = sorted(
        _normalize_predicate_text(item, roles)
        for item in (meta.get("required") or [])
    )
    world_facts = sorted(
        (
            _normalize_predicate_text(key, roles),
            str(value),
        )
        for key, value in (meta.get("world_facts") or {}).items()
    )
    state = public.execution_state
    state_payload: dict[str, Any] | None = None
    if state is not None:
        state_payload = {
            "revision": state.revision,
            "achieved": sorted(
                _normalize_predicate_text(item, roles) for item in state.achieved
            ),
            "remaining": sorted(
                _normalize_predicate_text(item, roles) for item in state.remaining
            ),
            "holding": roles.get(state.holding or "", state.holding)
            if state.holding
            else None,
            "tool": roles.get(state.tool or "", state.tool) if state.tool else None,
            "facts": sorted(
                (_normalize_predicate_text(key, roles), str(value))
                for key, value in state.facts.items()
            ),
            "pending_exit": sorted(state.pending_exit),
            "replans": state.replans,
        }
    negation, negated = _negation_info(public.task)
    contract_version = getattr(case, "contract_version", "sg-1") or "sg-1"
    profile_version = getattr(case, "profile_version", None) or meta.get(
        "profile_version"
    )
    requirements = sorted(str(item) for item in (meta.get("requirements") or []))
    if not requirements and meta.get("requirement"):
        requirements = sorted({str(meta["requirement"])})
    return {
        "contract_version": contract_version,
        "profile_version": profile_version,
        "motion_requirements": requirements,
        "family": case.family,
        "status": case.status,
        "objects": sorted(roles.values()),
        "robot": {
            "tool": roles.get(public.robot.tool or "", public.robot.tool)
            if public.robot.tool
            else None,
            "holding": roles.get(public.robot.holding or "", public.robot.holding)
            if public.robot.holding
            else None,
        },
        "execution_state": state_payload,
        "dependencies": deps,
        "preferences": prefs,
        "requires": requires,
        "order_mode": _order_mode(case, normalized_task),
        "negation": negation,
        "negated_terms": negated,
        "goals": goals,
        "required": required,
        "world_facts": world_facts,
        "test_only": bool(case.test_only),
    }


def hard_signature(case: Case) -> str:
    return hashlib.sha256(
        canonical_json(hard_components(case)).encode("utf-8")
    ).hexdigest()


def structural_signature(
    case: Case, components: Mapping[str, Any] | None = None
) -> str:
    """Hidden obligations/roles/dependencies/permissions/tools/state hash."""
    payload = {
        "hard": components if components is not None else hard_components(case),
        "task_roles": _semantic_tokens(case.public.task),
        "answer_status": _answer_data(case).get("status"),
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


# ------------------------------------------------------------------ decisions
class DedupDecision(StrictModel):
    case_id: str
    status: Literal["new", "duplicate", "distinct", "quarantine"]
    reason: str | None = None
    duplicate_of: str | None = None
    cosine: float | None = None
    group_id: str | None = None
    structural_match: bool = False
    vector_source: str = "fixture"
    fixture: bool = True
    quarantined: bool = False
    related_group: str | None = None


@dataclass
class IndexEntry:
    case_id: str
    request_hash: str
    structure_hash: str
    hard_signature: str
    components: dict[str, Any]
    vector: list[float]
    answer_hash: str
    group_id: str
    vector_source: str
    fixture: bool
    test_only: bool = False
    semantic_key: str = ""


def _diff_reason(
    left: Mapping[str, Any], right: Mapping[str, Any]
) -> str | None:
    if left.get("negation") != right.get("negation") or left.get(
        "negated_terms"
    ) != right.get("negated_terms"):
        return "negation_diff"
    if (
        left.get("order_mode") != right.get("order_mode")
        or left.get("dependencies") != right.get("dependencies")
        or left.get("preferences") != right.get("preferences")
        or left.get("requires") != right.get("requires")
    ):
        return "order_diff"
    if (
        left.get("execution_state") != right.get("execution_state")
        or left.get("robot") != right.get("robot")
    ):
        return "state_diff"
    return "structure_diff"


class DedupIndex:
    """Batched local dedup index with exact verification and optional HNSW."""

    def __init__(
        self,
        *,
        dedup_config: DedupConfig | None = None,
        embedder: Embedder | None = None,
        store: Any = None,
        run_id: str | None = None,
        batch_size: int | None = None,
        threshold: float | None = None,
        neighbors: int | None = None,
        exact_limit: int = 64,
    ) -> None:
        self.config = dedup_config or DedupConfig()
        if embedder is None:
            embedder, self.embedder_info = build_embedder(dedup_config)
        else:
            self.embedder_info = {
                "source": getattr(embedder, "source", "fixture"),
                "fixture": bool(getattr(embedder, "fixture", True)),
                "fallback_reason": None,
            }
        self.embedder = embedder
        self.store = store
        self.run_id = run_id
        self.batch_size = int(batch_size or self.config.batch_size)
        self.threshold = float(
            self.config.cosine_threshold if threshold is None else threshold
        )
        self.neighbors = int(self.config.neighbors if neighbors is None else neighbors)
        self.entries: dict[str, IndexEntry] = {}
        self.decisions: dict[str, DedupDecision] = {}
        self._order: list[str] = []
        self.exact_limit = int(exact_limit)
        self.candidate_backend = "exact"
        self._by_request_hash: dict[str, str] = {}
        self._by_hard_signature: dict[str, list[str]] = {}
        self._by_semantic_key: dict[str, list[str]] = {}
        self.vector_source = str(getattr(embedder, "source", "fixture"))
        self.fixture = bool(getattr(embedder, "fixture", True))
        self.model_hash = str(getattr(embedder, "model_hash", ""))
        self._ann_index: Any = None
        self._ann_labels: dict[int, str] = {}
        self.ann_backend = "exact"
        self.version_key: tuple[str, str | None] | None = None
        self._init_ann()

    def __len__(self) -> int:
        return len(self.entries)

    def _init_ann(self) -> None:
        if self.ann_backend == "hnswlib":
            return
        try:
            import hnswlib  # type: ignore

            self._hnswlib = hnswlib
            self.ann_backend = "hnswlib"
            self._ann_index = hnswlib.Index(
                space="cosine", dim=int(self.embedder.dim)
            )
            self._ann_index.init_index(
                max_elements=max(1024, len(self.entries) + 1024),
                ef_construction=200,
                M=16,
            )
            self._ann_index.set_ef(max(32, self.neighbors))
        except Exception:  # noqa: BLE001 - optional dependency
            self._hnswlib = None
            self._ann_index = None
            self.ann_backend = "exact"

    def _ann_add(self, label: int, vector: list[float]) -> None:
        if self._ann_index is None:
            return
        try:
            if label >= int(self._ann_index.get_max_elements()):
                self._ann_index.resize_index(
                    max(label + 1024, int(self._ann_index.get_max_elements()) * 2)
                )
            self._ann_index.add_items([vector], [label])
        except Exception:  # noqa: BLE001
            self.ann_backend = "exact"
            self._ann_index = None

    def _index_entry(self, entry: IndexEntry) -> None:
        self._by_request_hash.setdefault(entry.request_hash, entry.case_id)
        self._by_hard_signature.setdefault(entry.hard_signature, []).append(
            entry.case_id
        )
        if entry.semantic_key:
            self._by_semantic_key.setdefault(entry.semantic_key, []).append(
                entry.case_id
            )

    def _add_entry(self, entry: IndexEntry) -> None:
        self.entries[entry.case_id] = entry
        self._order.append(entry.case_id)
        self._index_entry(entry)
        label = len(self._order) - 1
        self._ann_labels[label] = entry.case_id
        self._ann_add(label, entry.vector)
        if self.store is not None and self.run_id is not None:
            self.store.save_dedup_vector(
                self.run_id,
                case_id=entry.case_id,
                request_hash=entry.request_hash,
                structure_hash=entry.hard_signature,
                vector=entry.vector,
                vector_source=entry.vector_source,
                model_hash=self.model_hash,
                threshold=self.threshold,
                group_id=entry.group_id,
                semantic_key=entry.semantic_key or None,
            )

    def restore_from_store(self) -> int:
        if self.store is None or self.run_id is None:
            return 0
        restored = 0
        for row in self.store.dedup_vectors_for_run(self.run_id):
            vector = [float(v) for v in json.loads(row["vector_json"])]
            case_id = str(row["case_id"])
            if case_id in self.entries:
                continue
            # Structural components are reconstructed from the stored hash
            # fields; full exact comparison still uses hashes and vectors.
            entry = IndexEntry(
                case_id=case_id,
                request_hash=str(row["request_hash"]),
                structure_hash=str(row["structure_hash"]),
                hard_signature=str(row["structure_hash"]),
                components={},
                vector=vector,
                answer_hash="",
                group_id=str(row.get("group_id") or case_id),
                vector_source=str(row["vector_source"]),
                fixture=str(row["vector_source"]).startswith("fixture"),
                semantic_key=str(row.get("semantic_key") or ""),
            )
            self.entries[case_id] = entry
            self._order.append(case_id)
            self._index_entry(entry)
            label = len(self._order) - 1
            self._ann_labels[label] = case_id
            self._ann_add(label, vector)
            if entry.fixture:
                self.fixture = True
            restored += 1
        if len(self.entries) > self.exact_limit and self.ann_backend == "exact":
            self.candidate_backend = "semantic_buckets+exact_cosine"
        return restored

    def exact_search(
        self, vector: Sequence[float], *, k: int | None = None, threshold: float | None = None
    ) -> list[tuple[str, float]]:
        k = int(k or self.neighbors)
        scored = [
            (entry.case_id, cosine_similarity(vector, entry.vector))
            for entry in self.entries.values()
        ]
        if threshold is not None:
            scored = [item for item in scored if item[1] >= threshold]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:k]

    def search(
        self, vector: Sequence[float], *, k: int | None = None
    ) -> list[tuple[str, float]]:
        k = int(k or self.neighbors)
        if self._ann_index is None or not self.entries:
            return self.exact_search(vector, k=k)
        try:
            labels, _distances = self._ann_index.knn_query(
                [list(vector)], k=min(max(k, 1), len(self.entries))
            )
            candidates: list[tuple[str, float]] = []
            for label in labels[0]:
                case_id = self._ann_labels.get(int(label))
                if case_id is None or case_id not in self.entries:
                    continue
                # Mandatory exact cosine recomputation for candidates.
                score = cosine_similarity(vector, self.entries[case_id].vector)
                candidates.append((case_id, score))
            candidates.sort(key=lambda item: (-item[1], item[0]))
            return candidates[:k]
        except Exception:  # noqa: BLE001
            return self.exact_search(vector, k=k)

    def verify_recall(
        self, queries: Iterable[Sequence[float]], *, k: int | None = None
    ) -> float:
        recalls: list[float] = []
        for query in queries:
            expected = [cid for cid, _ in self.exact_search(query, k=k)]
            got = [cid for cid, _ in self.search(query, k=k)]
            if not expected:
                continue
            recalls.append(
                len(set(expected) & set(got)) / len(set(expected))
            )
        if not recalls:
            return 1.0
        return sum(recalls) / len(recalls)

    def _candidate_ids(
        self,
        vector: Sequence[float],
        hard_sig: str,
        semantic_key: str,
    ) -> list[tuple[str, float]]:
        if len(self.entries) <= self.exact_limit:
            ranked = self.search(vector, k=max(self.neighbors, len(self.entries)))
            exact = self.exact_search(
                vector, k=max(self.neighbors, len(self.entries))
            )
            seen: set[str] = set()
            merged: list[tuple[str, float]] = []
            for cid, score in [*ranked, *exact]:
                if cid in seen:
                    continue
                seen.add(cid)
                merged.append((cid, score))
            return merged

        # Large index: use deterministic blocking candidates (and optional
        # ANN) and recompute exact cosine only for those candidates.
        candidate_ids: list[str] = []
        seen: set[str] = set()
        if semantic_key:
            for cid in self._by_semantic_key.get(semantic_key, ()):
                if cid not in seen and cid in self.entries:
                    seen.add(cid)
                    candidate_ids.append(cid)
        if self._ann_index is not None:
            for cid, _ in self.search(vector, k=max(self.neighbors, 1)):
                if cid not in seen and cid in self.entries:
                    seen.add(cid)
                    candidate_ids.append(cid)
        merged = [
            (cid, cosine_similarity(vector, self.entries[cid].vector))
            for cid in candidate_ids
        ]
        return merged

    def _decide_one(
        self,
        case: Case,
        request_hash: str,
        structure_hash: str,
        hard_sig: str,
        components: dict[str, Any],
        vector: list[float],
        answer_hash: str,
        semantic_key: str = "",
    ) -> tuple[DedupDecision, IndexEntry | None]:
        if len(self.entries) > self.exact_limit:
            self.candidate_backend = "semantic_buckets+exact_cosine"
        # 1. Exact canonical public request hash (O(1) lookup).
        existing_id = self._by_request_hash.get(request_hash)
        if existing_id is not None and existing_id in self.entries:
            entry = self.entries[existing_id]
            if entry.answer_hash and entry.answer_hash != answer_hash:
                return (
                    DedupDecision(
                        case_id=case.case_id,
                        status="quarantine",
                        reason="conflict_same_input_different_answer",
                        duplicate_of=entry.case_id,
                        cosine=1.0,
                        group_id=entry.group_id,
                        structural_match=entry.hard_signature == hard_sig,
                        vector_source=self.vector_source,
                        fixture=self.fixture,
                        quarantined=True,
                    ),
                    None,
                )
            return (
                DedupDecision(
                    case_id=case.case_id,
                    status="duplicate",
                    reason="exact_request",
                    duplicate_of=entry.case_id,
                    cosine=1.0,
                    group_id=entry.group_id,
                    structural_match=entry.hard_signature == hard_sig,
                    vector_source=self.vector_source,
                    fixture=self.fixture,
                    related_group=entry.group_id,
                ),
                None,
            )

        merged = self._candidate_ids(vector, hard_sig, semantic_key)
        merged.sort(key=lambda item: (-item[1], item[0]))
        best_entry = self.entries[merged[0][0]] if merged else None
        best_score = merged[0][1] if merged else None
        high = [
            (self.entries[cid], score)
            for cid, score in merged
            if score >= self.threshold
        ]
        for entry, score in high:
            if entry.hard_signature == hard_sig:
                if entry.answer_hash and entry.answer_hash != answer_hash:
                    return (
                        DedupDecision(
                            case_id=case.case_id,
                            status="quarantine",
                            reason="conflict_same_structure_different_answer",
                            duplicate_of=entry.case_id,
                            cosine=score,
                            group_id=entry.group_id,
                            structural_match=True,
                            vector_source=self.vector_source,
                            fixture=self.fixture,
                            quarantined=True,
                        ),
                        None,
                    )
                return (
                    DedupDecision(
                        case_id=case.case_id,
                        status="duplicate",
                        reason="semantic_similarity",
                        duplicate_of=entry.case_id,
                        cosine=score,
                        group_id=entry.group_id,
                        structural_match=True,
                        vector_source=self.vector_source,
                        fixture=self.fixture,
                        related_group=entry.group_id,
                    ),
                    None,
                )

        if best_entry is not None and best_entry.components:
            diff = _diff_reason(components, best_entry.components)
            is_continuation = case.public.execution_state is not None
            related = (
                (best_score is not None and best_score >= self.threshold)
                or (
                    is_continuation
                    and components.get("objects") == best_entry.components.get("objects")
                )
                or (
                    diff in {"order_diff", "negation_diff"}
                    and best_score is not None
                    and best_score >= max(0.5, self.threshold * 0.5)
                )
            )
            if related and diff is not None:
                inherit = diff in {"order_diff", "state_diff"}
                group_id = best_entry.group_id if inherit else case.group_id
                decision = DedupDecision(
                    case_id=case.case_id,
                    status="distinct",
                    reason=diff,
                    duplicate_of=None,
                    cosine=best_score,
                    group_id=group_id,
                    structural_match=False,
                    vector_source=self.vector_source,
                    fixture=self.fixture,
                    related_group=best_entry.group_id if inherit else None,
                )
                entry = IndexEntry(
                    case_id=case.case_id,
                    request_hash=request_hash,
                    structure_hash=structure_hash,
                    hard_signature=hard_sig,
                    components=components,
                    vector=vector,
                    answer_hash=answer_hash,
                    group_id=group_id,
                    vector_source=self.vector_source,
                    fixture=self.fixture,
                    test_only=bool(case.test_only),
                    semantic_key=semantic_key,
                )
                return decision, entry

        entry = IndexEntry(
            case_id=case.case_id,
            request_hash=request_hash,
            structure_hash=structure_hash,
            hard_signature=hard_sig,
            components=components,
            vector=vector,
            answer_hash=answer_hash,
            group_id=case.group_id,
            vector_source=self.vector_source,
            fixture=self.fixture,
            test_only=bool(case.test_only),
            semantic_key=semantic_key,
        )
        return (
            DedupDecision(
                case_id=case.case_id,
                status="new",
                reason=None,
                duplicate_of=None,
                cosine=best_score,
                group_id=case.group_id,
                structural_match=False,
                vector_source=self.vector_source,
                fixture=self.fixture,
            ),
            entry,
        )

    def add_case(self, case: Case) -> DedupDecision:
        return self.add_cases([case])[0]

    def add_cases(self, cases: Sequence[Case]) -> list[DedupDecision]:
        decisions: list[DedupDecision] = []
        for case in cases:
            key = (
                str(getattr(case, "contract_version", "sg-1") or "sg-1"),
                getattr(case, "profile_version", None),
            )
            if self.version_key is None:
                self.version_key = key
            elif key != self.version_key:
                raise ValueError(
                    "mixed_contract_version_or_profile: "
                    f"{self.version_key!r} != {key!r}"
                )
        for start in range(0, len(cases), max(self.batch_size, 1)):
            batch = list(cases[start : start + max(self.batch_size, 1)])
            vectors = self.embedder.embed_batch(
                [f"{case.public.task} {' '.join(sorted(_id_roles(case).values()))}" for case in batch]
            )
            # Fix decisions in candidate-number order, never network order.
            for case, vector in zip(batch, vectors, strict=True):
                request_hash = canonical_request_hash(case)
                components = hard_components(case)
                structure_hash = structural_signature(case, components)
                hard_sig = hashlib.sha256(
                    canonical_json(components).encode("utf-8")
                ).hexdigest()
                answer_hash = _answer_fingerprint(case)
                semantic_key = _semantic_key_for_case(case)
                decision, entry = self._decide_one(
                    case,
                    request_hash,
                    structure_hash,
                    hard_sig,
                    components,
                    vector,
                    answer_hash,
                    semantic_key,
                )
                self.decisions[case.case_id] = decision
                if entry is not None:
                    self._add_entry(entry)
                decisions.append(decision)
        return decisions


def evaluate_threshold(
    embedder: Embedder,
    labeled_pairs: Sequence[tuple[str, str, bool]],
    *,
    threshold: float,
) -> dict[str, Any]:
    """Precision/recall of a threshold on labeled pairs (fixture marked)."""
    tp = fp = fn = 0
    scores: list[dict[str, Any]] = []
    for left, right, expected_duplicate in labeled_pairs:
        score = cosine_similarity(embedder.embed(left), embedder.embed(right))
        predicted = score >= threshold
        if predicted and expected_duplicate:
            tp += 1
        elif predicted and not expected_duplicate:
            fp += 1
        elif not predicted and expected_duplicate:
            fn += 1
        scores.append(
            {
                "left": left,
                "right": right,
                "expected_duplicate": expected_duplicate,
                "cosine": round(score, 6),
                "predicted_duplicate": predicted,
            }
        )
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    return {
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "pairs": scores,
        "fixture": bool(getattr(embedder, "fixture", True)),
        "vector_source": getattr(embedder, "source", "fixture"),
        "interpretation": (
            "fixture vectors check threshold plumbing only, not real embedding "
            "model quality; ANN recall does not prove absence of all semantic duplicates"
        ),
    }


__all__ = [
    "DedupDecision",
    "DedupIndex",
    "Embedder",
    "FixtureEmbedder",
    "IndexEntry",
    "LocalSentenceTransformerEmbedder",
    "build_embedder",
    "canonical_request_hash",
    "cosine_similarity",
    "evaluate_threshold",
    "hard_components",
    "hard_signature",
    "structural_signature",
]
