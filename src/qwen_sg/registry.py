"""Versioned local capability registry for the Lightweight Cobot (sg-2).

The registry is a read-only offline snapshot of a concrete installation.  It
contains no network calls and no secret material.  ``pilz_industrial_motion_planner``
is normalised to the canonical pipeline id ``pilz`` while the original source
identifier is preserved on every pair.

Fixtures live under ``tests/fixtures/`` (partial installation snapshot) and the
public projection is embedded in ``src/qwen_sg/catalogs/cobot_v2.yaml``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, field_validator, model_validator

from qwen_sg.models import StrictModel

GoalTypeName = Literal[
    "joints", "named", "pose", "relative", "cartesian", "circular", "sequence"
]
ALL_GOAL_TYPES: tuple[GoalTypeName, ...] = (
    "joints",
    "named",
    "pose",
    "relative",
    "cartesian",
    "circular",
    "sequence",
)

PIPELINE_CANONICAL: dict[str, str] = {
    "pilz_industrial_motion_planner": "pilz",
}

# Coverage reference from MoveIt 2.12.4 (25 OMPL + 4 Pilz + CHOMP + STOMP).
OMPL_BENCHMARK_IDS: tuple[str, ...] = (
    "ompl/RRTConnect",
    "ompl/RRT",
    "ompl/RRTstar",
    "ompl/RRTsharp",
    "ompl/RRTXstatic",
    "ompl/InformedRRTstar",
    "ompl/PRM",
    "ompl/PRMstar",
    "ompl/LazyPRM",
    "ompl/LazyPRMstar",
    "ompl/KPIECE",
    "ompl/LBKPIECE",
    "ompl/BKPIECE",
    "ompl/EST",
    "ompl/BiEST",
    "ompl/SBL",
    "ompl/ProjEST",
    "ompl/STRIDE",
    "ompl/PDST",
    "ompl/FMT",
    "ompl/BFMT",
    "ompl/AORRTC",
    "ompl/Thunder",
    "ompl/Lightning",
    "ompl/CForest",
)
PILZ_BENCHMARK_IDS: tuple[str, ...] = (
    "pilz/PTP",
    "pilz/LIN",
    "pilz/CIRC",
    "pilz/SEQUENCE",
)
MOVIT_BENCHMARK_IDS: tuple[str, ...] = (
    *OMPL_BENCHMARK_IDS,
    *PILZ_BENCHMARK_IDS,
    "chomp/CHOMP",
    "stomp/STOMP",
)


class RegistryError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


class RegistryVersionError(RegistryError):
    pass


class CoverageError(RegistryError):
    pass


def canonical_pipeline_id(value: str) -> str:
    return PIPELINE_CANONICAL.get(value, value)


def normalize_pair_id(value: str) -> tuple[str, str, str]:
    """Return ``(canonical_pair_id, pipeline, planner_id)``.

    Only the documented ``pilz_industrial_motion_planner`` alias is mapped;
    other names are never guessed.
    """
    if not isinstance(value, str) or value.count("/") != 1:
        raise RegistryError("INVALID_PAIR_ID", f"pair id must be pipeline/planner, got {value!r}")
    pipeline, planner = value.split("/", 1)
    if not pipeline or not planner or not pipeline.replace("_", "").isalnum() or not planner.replace("_", "").isalnum():
        raise RegistryError("INVALID_PAIR_ID", f"bad pair id {value!r}")
    canonical = canonical_pipeline_id(pipeline)
    return f"{canonical}/{planner}", canonical, planner


class FrameSpec(StrictModel):
    kind: Literal["world", "base_link", "tcp", "tool", "sensor", "other"] = "other"
    parent: str | None = None

    @field_validator("parent")
    @classmethod
    def _parent(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str) or not value.replace("_", "").isalnum():
            raise ValueError("frame parent must be an identifier")
        return value


class ParameterSpec(StrictModel):
    type: Literal["integer", "number", "boolean", "string"] = "number"
    min: float | None = None
    max: float | None = None
    unit: str | None = None
    required: bool = False
    default: Any = None
    overridable: bool = False

    @field_validator("default")
    @classmethod
    def _default(cls, value: Any) -> Any:
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("parameter default must be finite")
        if value is not None and not isinstance(value, (bool, int, float, str)):
            raise ValueError("parameter default must be a scalar")
        return value

    @model_validator(mode="after")
    def _bounds(self) -> ParameterSpec:
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError("parameter min cannot exceed max")
        return self


class JointGroupSpec(StrictModel):
    joint_names: list[str] = Field(min_length=1)
    lower: list[float] = Field(min_length=1)
    upper: list[float] = Field(min_length=1)
    units: Literal["rad"] = "rad"

    @field_validator("joint_names")
    @classmethod
    def _names(cls, values: list[str]) -> list[str]:
        if len(values) != len(set(values)):
            raise ValueError("duplicate joint name")
        for value in values:
            if not isinstance(value, str) or not value.replace("_", "").isalnum():
                raise ValueError("joint name must be an identifier")
        return values

    @model_validator(mode="after")
    def _limits(self) -> JointGroupSpec:
        if not (len(self.joint_names) == len(self.lower) == len(self.upper)):
            raise ValueError("joint names/limits must have the same length")
        for low, high in zip(self.lower, self.upper):
            if low >= high:
                raise ValueError("joint lower limit must be below upper limit")
        return self


class RegistryConstraints(StrictModel):
    joint_groups: dict[str, JointGroupSpec] = Field(default_factory=dict)
    velocity_scale_min: float = 0.0
    velocity_scale_max: float = 1.0
    acceleration_scale_min: float = 0.0
    acceleration_scale_max: float = 1.0
    planning_time_min: float = 0.0
    planning_time_max: float = 60.0
    cartesian_completeness_min: float = 0.999
    cartesian_step_m: float = 0.01
    max_blend_m: float = 0.05
    servo_ttl_min: float = 0.0
    servo_ttl_max: float = 2.0
    servo_timeout_min: float = 0.0
    servo_timeout_max: float = 2.0
    parallel_timeout_max: float = 60.0

    @model_validator(mode="after")
    def _ranges(self) -> RegistryConstraints:
        if self.velocity_scale_min < 0 or self.velocity_scale_max > 1:
            raise ValueError("velocity scale bounds must stay within [0, 1]")
        if self.acceleration_scale_min < 0 or self.acceleration_scale_max > 1:
            raise ValueError("acceleration scale bounds must stay within [0, 1]")
        if self.planning_time_min < 0 or self.planning_time_max > 60:
            raise ValueError("planning time bounds must stay within [0, 60]")
        if self.servo_ttl_max > 2 or self.servo_timeout_max > 2:
            raise ValueError("servo TTL/timeout upper bounds must not exceed 2 seconds")
        return self


class MotionProfileEntry(StrictModel):
    velocity_scale: float = 0.5
    acceleration_scale: float = 0.5
    planning_time: float = 10.0
    timeout: float = 10.0
    allowed_parameters: list[str] = Field(default_factory=list)

    @field_validator("allowed_parameters")
    @classmethod
    def _params(cls, values: list[str]) -> list[str]:
        if len(values) != len(set(values)):
            raise ValueError("allowed_parameters must be unique")
        return values


class PairCapability(StrictModel):
    pipeline: str
    planner: str
    original_pipeline_id: str | None = None
    original_pair_id: str | None = None
    supported_goals: list[GoalTypeName] = Field(min_length=1)
    capabilities: list[str] = Field(default_factory=list)
    parameters: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _normalize(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        raw_pipeline = out.get("pipeline")
        if isinstance(raw_pipeline, str) and raw_pipeline:
            canonical = canonical_pipeline_id(raw_pipeline)
            if not out.get("original_pipeline_id") and canonical != raw_pipeline:
                out["original_pipeline_id"] = raw_pipeline
            out["pipeline"] = canonical
        if out.get("pipeline") and out.get("planner") and not out.get("original_pair_id"):
            out["original_pair_id"] = f"{data.get('pipeline', out['pipeline'])}/{out['planner']}"
        return out

    @field_validator("supported_goals")
    @classmethod
    def _goals(cls, values: list[GoalTypeName]) -> list[GoalTypeName]:
        if len(values) != len(set(values)):
            raise ValueError("pair supported_goals must be unique")
        return values

    @field_validator("capabilities", "parameters")
    @classmethod
    def _unique(cls, values: list[str]) -> list[str]:
        if len(values) != len(set(values)):
            raise ValueError("pair capabilities/parameters must be unique")
        return values


class TargetSpec(StrictModel):
    """Public target metadata (never contains pose/joint coordinates)."""

    kind: Literal[
        "motion", "named_position", "trajectory", "servo_profile", "servo_command"
    ] = "motion"
    goal_type: GoalTypeName | None = None
    object: str | None = None
    purpose: str = ""
    frame_id: str | None = None
    available: bool = True
    allowed_actions: list[str] = Field(default_factory=list)
    orientation_known: bool = False
    geometry_flags: list[str] = Field(default_factory=list)
    group: str | None = None
    contour_refs: list[str] = Field(default_factory=list)
    cycle_refs: list[str] = Field(default_factory=list)
    exact_contact: bool = False
    # Trajectory resource metadata.
    trusted: bool = True
    formats: list[Literal["json", "csv", "yaml", "other"]] = Field(default_factory=list)
    returned_versions: dict[str, str] = Field(default_factory=dict)
    initial_version: str | None = None
    # Servo profile/command metadata (trusted closed catalog values).
    profile_ref: str | None = None
    command_kind: Literal["joints", "twist", "pose"] | None = None
    joint_names: list[str] = Field(default_factory=list)
    velocities: list[float] | None = None
    offsets: list[float] | None = None
    linear: list[float] | None = None
    angular: list[float] | None = None
    pose_ref: str | None = None

    @field_validator("allowed_actions", "contour_refs", "cycle_refs", "joint_names")
    @classmethod
    def _identifiers(cls, values: list[str]) -> list[str]:
        for value in values:
            if not isinstance(value, str) or not value.replace("_", "").isalnum():
                raise ValueError(f"expected identifier, got {value!r}")
        return values

    @model_validator(mode="after")
    def _shape(self) -> TargetSpec:
        if self.kind in {"motion", "named_position"} and self.goal_type is None:
            raise ValueError("motion/catalog target requires goal_type")
        if self.kind == "named_position" and self.goal_type != "named":
            raise ValueError("named_position target requires goal_type=named")
        if self.kind in {"trajectory", "servo_profile", "servo_command"} and self.goal_type is not None:
            raise ValueError("resource target must not define goal_type")
        if len(self.allowed_actions) != len(set(self.allowed_actions)):
            raise ValueError("allowed_actions must be unique")
        for name in self.cycle_refs + self.contour_refs:
            if name == "":
                raise ValueError("reference must not be empty")
        if self.velocities is not None and len(self.velocities) != len(self.joint_names):
            raise ValueError("servo velocities must match joint_names length")
        if self.offsets is not None and len(self.offsets) != len(self.joint_names):
            raise ValueError("servo offsets must match joint_names length")
        if self.velocities is not None and self.offsets is not None:
            raise ValueError("servo command must define velocities or offsets, not both")
        if self.linear is not None and len(self.linear) != 3:
            raise ValueError("servo twist linear must have 3 components")
        if self.angular is not None and len(self.angular) != 3:
            raise ValueError("servo twist angular must have 3 components")
        return self


class CapabilitySnapshot(StrictModel):
    schema_version: Literal["cobot-registry-1"] = "cobot-registry-1"
    profile_version: str
    code_version: str
    source: str
    hash: str = ""
    # Optional provenance digests of the raw local /api/v1 documents used to
    # build this snapshot.  Empty for legacy/manual snapshots and omitted from
    # the canonical hash payload so their hashes stay unchanged.
    source_documents: dict[str, str] = Field(default_factory=dict)
    pairs: dict[str, PairCapability] = Field(min_length=1)
    supported_goals: list[GoalTypeName] = Field(min_length=1)
    capabilities: list[str] = Field(default_factory=list)
    parameters: dict[str, ParameterSpec] = Field(default_factory=dict)
    constraints: RegistryConstraints = Field(default_factory=RegistryConstraints)
    frames: dict[str, FrameSpec] = Field(min_length=1)
    tools: list[str] = Field(default_factory=list)
    named_targets: dict[str, TargetSpec] = Field(default_factory=dict)
    profiles: dict[str, MotionProfileEntry] = Field(default_factory=dict)
    coverage: Literal["partial", "full"] = "partial"
    gaps: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _normalize(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        raw_pairs = out.get("pairs")
        if isinstance(raw_pairs, list):
            items = []
            for entry in raw_pairs:
                if not isinstance(entry, dict) or "pipeline" not in entry or "planner" not in entry:
                    raise ValueError("pair list entries require pipeline/planner")
                items.append(entry)
            raw_pairs = {f"{e['pipeline']}/{e['planner']}": e for e in items}
            out["pairs"] = raw_pairs
        if isinstance(raw_pairs, dict):
            normalized: dict[str, Any] = {}
            for raw_key, value in raw_pairs.items():
                if not isinstance(value, dict):
                    raise ValueError("pair capability must be a mapping")  # noqa: TRY004
                entry = copy.deepcopy(value)
                raw_key_text = str(raw_key)
                raw_key_pipeline = (
                    raw_key_text.split("/", 1)[0] if "/" in raw_key_text else None
                )
                raw_key_planner = (
                    raw_key_text.split("/", 1)[1] if "/" in raw_key_text else None
                )
                if "pipeline" not in entry or "planner" not in entry:
                    if raw_key_pipeline is None or raw_key_planner is None:
                        raise ValueError(f"bad pair id {raw_key_text!r}")
                    entry.setdefault("pipeline", raw_key_pipeline)
                    entry.setdefault("planner", raw_key_planner)
                raw_pipeline = entry.get("pipeline", "")
                if raw_key_pipeline is not None and canonical_pipeline_id(raw_key_pipeline) != raw_key_pipeline:
                    entry.setdefault("original_pipeline_id", raw_key_pipeline)
                else:
                    entry.setdefault("original_pipeline_id", raw_pipeline)
                entry.setdefault("original_pair_id", raw_key_text)
                try:
                    canonical_key, pipeline, planner = normalize_pair_id(
                        f"{entry['pipeline']}/{entry['planner']}"
                    )
                except RegistryError as exc:
                    raise ValueError(str(exc)) from exc
                entry["pipeline"] = pipeline
                entry["planner"] = planner
                if canonical_key in normalized:
                    raise ValueError(f"duplicate normalised pair {canonical_key!r}")
                normalized[canonical_key] = entry
            out["pairs"] = normalized
        return out

    @field_validator("profile_version", "code_version", "source")
    @classmethod
    def _nonempty(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("registry version/source fields must not be blank")
        return value

    @field_validator("pairs")
    @classmethod
    def _pairs(cls, values: dict[str, PairCapability]) -> dict[str, PairCapability]:
        for key, pair in values.items():
            canonical, pipeline, planner = normalize_pair_id(key)
            if canonical != key:
                raise ValueError(f"pair key {key!r} is not canonical")
            if pair.pipeline != pipeline or pair.planner != planner:
                raise ValueError(f"pair {key!r} disagrees with its pipeline/planner fields")
        return values

    @field_validator("supported_goals")
    @classmethod
    def _supported(cls, values: list[GoalTypeName]) -> list[GoalTypeName]:
        if len(values) != len(set(values)):
            raise ValueError("supported_goals must be unique")
        return values

    @field_validator("capabilities", "tools", "gaps")
    @classmethod
    def _unique_names(cls, values: list[str]) -> list[str]:
        if len(values) != len(set(values)):
            raise ValueError("capabilities/tools/gaps must be unique")
        for value in values:
            if not isinstance(value, str) or not value:
                raise ValueError("entries must be non-empty strings")
        return values

    @model_validator(mode="after")
    def _consistent(self) -> CapabilitySnapshot:
        for pair_id, pair in self.pairs.items():
            extra = set(pair.supported_goals) - set(self.supported_goals)
            if extra:
                raise ValueError(f"pair {pair_id!r} uses unsupported goals {sorted(extra)}")
        # Frame parents must exist and the parent graph must be acyclic.
        for name, frame in self.frames.items():
            if not name or not name.replace("_", "").isalnum():
                raise ValueError(f"invalid frame name {name!r}")
            if frame.parent is not None and frame.parent not in self.frames:
                raise ValueError(f"frame {name!r} has unknown parent {frame.parent!r}")
        for name in self.frames:
            seen: set[str] = set()
            current: str | None = name
            while current is not None:
                if current in seen:
                    raise ValueError("frame parent cycle")
                seen.add(current)
                current = self.frames[current].parent
        for name in self.named_targets:
            if not name or not name.replace("_", "").isalnum():
                raise ValueError(f"invalid named target {name!r}")
        for profile_name, profile in self.profiles.items():
            if not profile_name or not profile_name.replace("_", "").isalnum():
                raise ValueError(f"invalid profile name {profile_name!r}")
            for param in profile.allowed_parameters:
                if param not in self.parameters:
                    raise ValueError(
                        f"profile {profile_name!r} allows unknown parameter {param!r}"
                    )
        return self

    @field_validator("source_documents")
    @classmethod
    def _source_documents(cls, values: dict[str, str]) -> dict[str, str]:
        for key, value in values.items():
            if (
                not isinstance(key, str)
                or not key.strip()
                or not isinstance(value, str)
                or not value.startswith("sha256:")
                or len(value) != 7 + 64
            ):
                raise ValueError(
                    "source_documents must map document names to sha256 digests"
                )
            int(value.split(":", 1)[1], 16)
        return values

    def canonical_payload(self) -> dict[str, Any]:
        data = self.model_dump(mode="json")
        data["hash"] = ""
        if not data.get("source_documents"):
            data.pop("source_documents", None)
        return data

    def computed_hash(self) -> str:
        raw = json.dumps(
            self.canonical_payload(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        return "sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def with_computed_hash(self) -> CapabilitySnapshot:
        return self.model_copy(update={"hash": self.computed_hash()})

    def verify_hash(self) -> bool:
        return not self.hash or self.hash == self.computed_hash()


def snapshot_digest(snapshot: CapabilitySnapshot) -> str:
    return snapshot.computed_hash()


def verify_snapshot_hash(snapshot: CapabilitySnapshot) -> bool:
    return snapshot.verify_hash()


class CoverageReport(StrictModel):
    profile_version: str
    coverage: Literal["partial", "full"]
    benchmark: list[str]
    registry_ids: list[str]
    matching: list[str]
    missing: list[str]
    unexpected: list[str]
    gaps: list[str]
    full_release_allowed: bool
    requires_new_profile_version: bool = False

    @property
    def composition_changed(self) -> bool:
        return bool(self.missing or self.unexpected)


def compare_registry_coverage(
    snapshot: CapabilitySnapshot,
    benchmark: tuple[str, ...] = MOVIT_BENCHMARK_IDS,
) -> CoverageReport:
    benchmark_ids = sorted({normalize_pair_id(value)[0] for value in benchmark})
    registry_ids = sorted(snapshot.pairs)
    matching = sorted(set(benchmark_ids) & set(registry_ids))
    missing = sorted(set(benchmark_ids) - set(registry_ids))
    unexpected = sorted(set(registry_ids) - set(benchmark_ids))
    gaps = sorted(set(snapshot.gaps) | set(missing))
    full_allowed = snapshot.coverage == "full" and not missing
    return CoverageReport(
        profile_version=snapshot.profile_version,
        coverage=snapshot.coverage,
        benchmark=benchmark_ids,
        registry_ids=registry_ids,
        matching=matching,
        missing=missing,
        unexpected=unexpected,
        gaps=gaps,
        full_release_allowed=full_allowed,
    )


def assert_full_release_allowed(snapshot: CapabilitySnapshot) -> CoverageReport:
    report = compare_registry_coverage(snapshot)
    if not report.full_release_allowed:
        raise CoverageError(
            "FULL_CORPUS_RELEASE_FORBIDDEN",
            "full corpus release is forbidden for this snapshot; "
            f"coverage={snapshot.coverage}, missing={report.missing}",
        )
    return report


def assert_pilot_allowed(snapshot: CapabilitySnapshot) -> CoverageReport:
    """A partial snapshot is explicitly allowed for an offline pilot."""
    if snapshot.coverage == "partial" and not snapshot.gaps:
        raise CoverageError("PARTIAL_GAPS_MISSING", "partial snapshot must list coverage gaps")
    return compare_registry_coverage(snapshot)


def snapshot_content_signature(snapshot: CapabilitySnapshot) -> str:
    payload = snapshot.canonical_payload()
    payload.pop("profile_version", None)
    payload.pop("hash", None)
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def validate_registry_change(
    previous: CapabilitySnapshot, current: CapabilitySnapshot
) -> None:
    """Changing pair composition/content requires a new profile/snapshot version."""
    if snapshot_content_signature(previous) == snapshot_content_signature(current):
        return
    if previous.profile_version == current.profile_version:
        raise RegistryVersionError(
            "PROFILE_VERSION_REQUIRED",
            "registry composition changed but profile_version was not incremented",
        )
    if previous.hash and current.hash and previous.hash == current.hash:
        raise RegistryVersionError(
            "SNAPSHOT_HASH_REQUIRED",
            "registry composition changed but snapshot hash was not updated",
        )


def pair_supports_goal(
    snapshot: CapabilitySnapshot, pair_id: str, goal_type: str
) -> tuple[bool, str]:
    try:
        canonical, _, _ = normalize_pair_id(pair_id)
    except RegistryError as exc:
        return False, exc.code
    pair = snapshot.pairs.get(canonical)
    if pair is None:
        return False, "UNKNOWN_PAIR"
    if goal_type not in pair.supported_goals:
        return False, "PAIR_GOAL_UNSUPPORTED"
    return True, "OK"


class RecipeMotionRequirement(StrictModel):
    goal_type: GoalTypeName
    pipeline: str | None = None
    planner: str | None = None
    required_capabilities: list[str] = Field(default_factory=list)


def check_pair_for_recipe(
    snapshot: CapabilitySnapshot, pair_id: str, requirement: RecipeMotionRequirement
) -> tuple[bool, str]:
    ok, code = pair_supports_goal(snapshot, pair_id, requirement.goal_type)
    if not ok:
        return ok, code
    canonical, pipeline, planner = normalize_pair_id(pair_id)
    if requirement.pipeline is not None and canonical_pipeline_id(requirement.pipeline) != pipeline:
        return False, "PAIR_PIPELINE_MISMATCH"
    if requirement.planner is not None and requirement.planner != planner:
        return False, "PAIR_PLANNER_MISMATCH"
    pair = snapshot.pairs[canonical]
    for capability in requirement.required_capabilities:
        if capability not in snapshot.capabilities and capability not in pair.capabilities:
            return False, "MISSING_CAPABILITY"
    return True, "OK"


def audit_recipe_compatibility(
    snapshot: CapabilitySnapshot, requirements: list[RecipeMotionRequirement]
) -> list[dict[str, str]]:
    issues: list[dict[str, str]] = []
    for index, requirement in enumerate(requirements):
        candidates = []
        if requirement.pipeline and requirement.planner:
            candidates = [
                normalize_pair_id(f"{requirement.pipeline}/{requirement.planner}")[0]
            ]
        else:
            for pair_id, pair in snapshot.pairs.items():
                if requirement.pipeline and canonical_pipeline_id(requirement.pipeline) != pair.pipeline:
                    continue
                if requirement.planner and requirement.planner != pair.planner:
                    continue
                candidates.append(pair_id)
        matched = False
        reasons: list[str] = []
        for pair_id in candidates:
            ok, code = check_pair_for_recipe(snapshot, pair_id, requirement)
            if ok:
                matched = True
                break
            reasons.append(code)
        if not matched:
            issues.append(
                {
                    "index": str(index),
                    "goal_type": requirement.goal_type,
                    "reason": reasons[0] if reasons else "NO_COMPATIBLE_PAIR",
                }
            )
    return issues


def frame_connected(snapshot: CapabilitySnapshot, source: str, target: str) -> bool:
    if source == target:
        return source in snapshot.frames
    if source not in snapshot.frames or target not in snapshot.frames:
        return False
    adjacency: dict[str, set[str]] = {name: set() for name in snapshot.frames}
    for name, frame in snapshot.frames.items():
        if frame.parent is not None:
            adjacency[name].add(frame.parent)
            adjacency[frame.parent].add(name)
    seen = {source}
    stack = [source]
    while stack:
        node = stack.pop()
        if node == target:
            return True
        for neighbour in adjacency[node]:
            if neighbour not in seen:
                seen.add(neighbour)
                stack.append(neighbour)
    return False


def frame_kind(snapshot: CapabilitySnapshot, name: str) -> str:
    frame = snapshot.frames.get(name)
    return frame.kind if frame is not None else "missing"


def load_registry(path: Path | str, *, hash_if_missing: bool = True) -> CapabilitySnapshot:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise RegistryError("INVALID_REGISTRY", "registry YAML must contain a mapping")
    snapshot = CapabilitySnapshot.model_validate(raw)
    if hash_if_missing and not snapshot.hash:
        snapshot = snapshot.with_computed_hash()
    if snapshot.coverage == "partial":
        missing = sorted(set(MOVIT_BENCHMARK_IDS) - set(snapshot.pairs))
        merged = sorted(set(snapshot.gaps) | set(missing))
        if merged != snapshot.gaps:
            snapshot = snapshot.model_copy(update={"gaps": merged})
    return snapshot


def default_partial_registry_path() -> Path:
    return Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "cobot_registry_partial.yaml"
