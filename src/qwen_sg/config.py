from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, field_validator, model_validator

from qwen_sg.llm.base import V1_STAGES, STAGES, StageName
from qwen_sg.models import StrictModel
from qwen_sg.providers import Profile

_SG2_ONLY_FIELDS = (
    "registry_snapshot",
    "registry_hash",
    "profile_version",
    "coverage",
    "status_counts",
    "ready_family_counts",
)
_V1_ONLY_FIELDS = (
    "vocabulary",
    "planner_profile",
    "preference_rules_version",
    "prompt_version",
    "run_mode",
    "accumulation",
)


class Budget(StrictModel):
    max_usd: float | None = Field(default=None, ge=0)
    max_attempts_per_stage: int = Field(default=3, ge=1)
    max_program_repairs: int = Field(default=0, ge=0, le=5)
    max_rationale_repairs: int = Field(default=0, ge=0, le=2)
    pause_after_rejections: int = Field(default=0, ge=0)
    request_timeout_seconds: float = Field(default=60.0, gt=0)
    retry_backoff_seconds: float = Field(default=0.05, ge=0)
    max_input_per_call: int | None = Field(default=None, ge=0)
    max_output_per_call: int | None = Field(default=None, ge=0)
    max_total_tokens: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _repair_attempt_budget(self) -> Budget:
        if self.max_program_repairs and self.max_program_repairs >= self.max_attempts_per_stage:
            raise ValueError(
                "max_program_repairs must be less than max_attempts_per_stage "
                "(the initial program call consumes one stage attempt)"
            )
        if self.max_rationale_repairs and self.max_rationale_repairs >= self.max_attempts_per_stage:
            raise ValueError(
                "max_rationale_repairs must be less than max_attempts_per_stage "
                "(the initial rationale call consumes one stage attempt)"
            )
        return self


class ExportConfig(StrictModel):
    variants: list[str] = Field(default_factory=lambda: ["direct", "reasoning"])
    rationale_max_tokens: int = Field(default=256, ge=1)
    shard_cases: int | None = Field(default=None, ge=1)
    tokenizer_path: str | None = None
    max_seq_length: int | None = Field(default=None, ge=1)

    @field_validator("variants")
    @classmethod
    def _variants(cls, values: list[str]) -> list[str]:
        allowed = {"direct", "reasoning"}
        if not values or any(value not in allowed for value in values):
            raise ValueError("variants must be a non-empty subset of direct/reasoning")
        if len(values) != len(set(values)):
            raise ValueError("variants must not repeat")
        return values


class DedupConfig(StrictModel):
    model: str = Field(default="fixture-hash-v1", min_length=1)
    model_path: str | None = None
    cosine_threshold: float = Field(default=0.96, ge=0.0, le=1.0)
    neighbors: int = Field(default=32, ge=1)
    batch_size: int = Field(default=128, ge=1)


class Config(StrictModel):
    seed: int = 42
    target_cases: int = Field(default=60, ge=1)
    max_candidates: int = Field(default=600, ge=1)
    providers: dict[str, Profile] = Field(min_length=1)
    routes: dict[StageName, list[str]]
    allow_metered_fallback: bool = False
    budget: Budget = Field(default_factory=Budget)
    export: ExportConfig = Field(default_factory=ExportConfig)
    database_path: str = "runs/qwen_sg.sqlite3"
    assembly_catalog: str = "assembly.yaml"
    scenario_ids: list[str] | None = None
    # Scale-profile fields (design §5; examples/scale.yaml).  All are
    # optional so the pilot configuration and older runs stay valid.
    splits: dict[str, int] | None = None
    status_weights: dict[str, int] | None = None
    ready_difficulty_weights: dict[str, int] | None = None
    ready_min_percent: dict[str, int] | None = None
    families: list[str] | None = None
    ready_family_weights: dict[str, int] | None = None
    test_only_recipes: list[str] | None = None
    min_families_per_split: int | None = Field(default=None, ge=0)
    min_test_only_percent_in_test: int | None = Field(default=None, ge=0, le=100)
    max_cases_per_group: int | None = Field(default=None, ge=1)
    dedup: DedupConfig | None = None
    workers: int | None = Field(default=None, ge=1)
    # Contract/profile selection for adapt-cobot-motion (sg-2).  Defaults keep
    # every legacy sg-1 configuration and run fingerprint byte-compatible.
    contract_version: Literal["sg-1", "sg-2", "v1"] = "sg-1"
    registry_snapshot: str | None = None
    registry_hash: str | None = None
    profile_version: str | None = None
    coverage: Literal["partial", "full", "pilot"] | None = None
    # v1 profile fields (defaults preserved in legacy compat_payload).
    vocabulary: str | None = None
    planner_profile: str = "iiwa_arm_31"
    preference_rules_version: str = "v1-preference-rules-1"
    prompt_version: str = "v1-prompts-7"
    binding_status: Literal["binding_unverified", "binding_verified"] = "binding_unverified"
    run_mode: Literal["pilot", "smoke"] = "pilot"
    accumulation: bool = False
    motion_catalog: str = "cobot_v2"
    status_counts: dict[str, int] | None = None
    ready_family_counts: dict[str, int] | None = None

    @field_validator("providers")
    @classmethod
    def _providers(cls, values: dict[str, Profile]) -> dict[str, Profile]:
        out: dict[str, Profile] = {}
        for name, profile in values.items():
            if not name or not name.replace("_", "").replace("-", "").isalnum():
                raise ValueError(f"invalid profile name {name!r}")
            out[name] = profile if profile.name == name else profile.model_copy(update={"name": name})
        return out

    @field_validator("routes")
    @classmethod
    def _routes(cls, values: dict[StageName, list[str]]) -> dict[StageName, list[str]]:
        missing = set(STAGES) - set(values)
        if missing:
            # v1 routes additionally contain program_check; legacy stages
            # must still all be present for every contract.
            raise ValueError(f"routes missing stages: {sorted(missing)}")
        for stage, names in values.items():
            if not names:
                raise ValueError(f"route for {stage} must not be empty")
            if len(names) != len(set(names)):
                raise ValueError(f"route for {stage} repeats a profile")
        return values

    @model_validator(mode="after")
    def _candidate_cap(self) -> Config:
        if self.max_candidates < self.target_cases:
            raise ValueError("max_candidates must be at least target_cases")
        return self

    @model_validator(mode="after")
    def _profile_refs(self) -> Config:
        for stage, names in self.routes.items():
            for name in names:
                if name not in self.providers:
                    raise ValueError(f"route {stage} references unknown profile {name!r}")
        return self

    @model_validator(mode="after")
    def _inherit_profile_timeouts(self) -> Config:
        """Use budget.request_timeout_seconds when a provider timeout is omitted.

        Provider drivers enforce their own call timeout, while dispatch also
        guards the whole call with budget.request_timeout_seconds.  Without
        this inheritance an omitted provider timeout silently stayed at 60s
        even when the config requested a longer timeout.
        """
        for name, profile in list(self.providers.items()):
            if "timeout_seconds" not in profile.model_fields_set:
                self.providers[name] = profile.model_copy(
                    update={"timeout_seconds": self.budget.request_timeout_seconds}
                )
        return self

    @model_validator(mode="after")
    def _contract_fields(self) -> Config:
        if self.contract_version == "sg-1":
            for field in _SG2_ONLY_FIELDS:
                if getattr(self, field) is not None:
                    raise ValueError(
                        f"{field} is only valid with contract_version: sg-2"
                    )
            for field in _V1_ONLY_FIELDS:
                if getattr(self, field) != Config.model_fields[field].default:
                    raise ValueError(
                        f"{field} is only valid with contract_version: v1"
                    )
            if self.binding_status != "binding_unverified":
                raise ValueError("binding_status is only valid with contract_version: sg-2")
        elif self.contract_version == "sg-2":
            for field in _V1_ONLY_FIELDS:
                if getattr(self, field) != Config.model_fields[field].default:
                    raise ValueError(
                        f"{field} is only valid with contract_version: v1"
                    )
            if not self.registry_snapshot:
                raise ValueError("sg-2 config requires registry_snapshot")
            if not self.registry_hash:
                raise ValueError("sg-2 config requires registry_hash")
            if self.coverage is None:
                raise ValueError("sg-2 config requires coverage")
        else:
            required_v1 = set(V1_STAGES) - set(self.routes)
            if required_v1:
                raise ValueError(
                    f"v1 config routes missing stages: {sorted(required_v1)}"
                )
            for field in ("registry_snapshot", "registry_hash"):
                if getattr(self, field) is not None:
                    raise ValueError(
                        f"{field} is not used with contract_version: v1"
                    )
        if self.contract_version != "v1":
            if self.budget.max_program_repairs:
                raise ValueError(
                    "budget.max_program_repairs is only valid with contract_version: v1"
                )
            if self.budget.max_rationale_repairs:
                raise ValueError(
                    "budget.max_rationale_repairs is only valid with contract_version: v1"
                )
            if self.accumulation:
                raise ValueError("accumulation is only valid with contract_version: v1")
            if self.budget.pause_after_rejections:
                raise ValueError(
                    "budget.pause_after_rejections is only valid with contract_version: v1"
                )
            if self.run_mode != "pilot":
                raise ValueError("run_mode is only valid with contract_version: v1")
        return self

    def compat_payload(self) -> dict[str, Any]:
        """Model payload that omits default newer-contract fields for legacy runs.

        This preserves old sg-1/sg-2 fingerprint/config bytes so existing stored
        runs stay resumable while new fields participate in their own contract.
        """
        data = self.model_dump(mode="json")
        if self.contract_version == "sg-1":
            for field in (
                "contract_version",
                "binding_status",
                "motion_catalog",
                *_SG2_ONLY_FIELDS,
                *_V1_ONLY_FIELDS,
            ):
                default = Config.model_fields[field].default
                if data.get(field) == default:
                    data.pop(field, None)
        elif self.contract_version == "sg-2":
            for field in _V1_ONLY_FIELDS:
                default = Config.model_fields[field].default
                if data.get(field) == default:
                    data.pop(field, None)
        if self.contract_version != "v1":
            budget = data.get("budget")
            if isinstance(budget, dict) and budget.get("max_rationale_repairs") == 0:
                budget.pop("max_rationale_repairs", None)
        return data

    def fingerprint(
        self,
        *,
        catalog_hash: str,
        template_hash: str,
        profile_hash: str | None = None,
        profile_version: str | None = None,
        coverage: str | None = None,
        quotas: dict[str, Any] | None = None,
        sample_ids: list[str] | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "config": self.compat_payload(),
            "catalog_hash": catalog_hash,
            "template_hash": template_hash,
        }
        if self.contract_version in {"sg-2", "v1"} or any(
            value is not None
            for value in (profile_hash, profile_version, coverage, quotas)
        ):
            payload["contract_version"] = self.contract_version
            payload["profile_hash"] = profile_hash or self.registry_hash
            payload["profile_version"] = profile_version or self.profile_version
            payload["coverage"] = coverage if coverage is not None else self.coverage
            payload["binding_status"] = self.binding_status
            if quotas is not None:
                payload["quotas"] = quotas
            if sample_ids is not None:
                payload["sample_ids"] = list(sample_ids)
        data = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(data.encode("utf-8")).hexdigest()

    def config_json(self) -> str:
        return json.dumps(
            self.compat_payload(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )


def load_config(path: Path) -> Config:
    raw: Any = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError("config YAML must contain a mapping")
    return Config.model_validate(raw)


def default_config_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "pilot.yaml"
