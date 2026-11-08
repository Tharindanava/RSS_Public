"""Validated experiment configuration (schema ``rss_hpe_v1``, design Appendix C).

Every section is a frozen dataclass. Unknown keys raise (no silent typos), defaults are documented here, and the
resolved configuration (all defaults filled in) is what gets saved with every run and hashed into its identity.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import json
import math
from pathlib import Path
from typing import Any, Mapping

import yaml

from rss_hpe import SCHEMA_VERSION
from rss_hpe.actions import ActionSchema, OPTIMIZER_SPECS
from rss_hpe.records import canonical_json, sha256_hex
from rss_hpe.rewards import RewardConfig
from rss_hpe.runner import RunnerConfig

DEFAULT_RECIPES = ("legacy_corr", "lagged_corr", "ng_corr", "psd_prior", "hsic", "joint_prior", "joint_prior_smooth")


class ConfigError(ValueError):
    pass


def _build(cls: type, data: Mapping[str, Any] | None, section: str, aliases: Mapping[str, str] | None = None):
    data = dict(data or {})
    for old, new in (aliases or {}).items():
        if old in data:
            data[new] = data.pop(old)
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ConfigError(f"Unknown key(s) in config section '{section}': {sorted(unknown)}")
    return cls(**data)


@dataclass(frozen=True)
class RunCfg:
    name: str = "run"
    output_root: str = "outputs/hpe"
    workers: int = 0  # 0 = use min(32, cpu_count - 2)
    device: str = "cpu"  # network device; the inner RSS solvers always run on CPU float64
    torch_threads: int = 1


@dataclass(frozen=True)
class GeometryCfg:
    quaternion_order: str = "wxyz"
    euler_order: str = "extrinsic_xyz"
    units: str = "radians"
    unmixing_relation: str = "v_s_equals_A_v_r"
    dtype_reference: str = "float64"

    def __post_init__(self) -> None:
        expected = ("wxyz", "extrinsic_xyz", "radians", "v_s_equals_A_v_r", "float64")
        got = (self.quaternion_order, self.euler_order, self.units, self.unmixing_relation, self.dtype_reference)
        if got != expected:
            raise ConfigError(f"Only the reference geometry {expected} is implemented; got {got}.")


@dataclass(frozen=True)
class DatasetCfg:
    root: str | None = None  # defaults to <run dir>/../datasets/<dataset_id>
    n_parent_cases: int = 10000
    variants_per_parent: int = 1
    split_fractions: tuple[float, float, float] = (0.70, 0.15, 0.15)
    sampling_hz: tuple[float, ...] = (50.0, 100.0, 200.0)
    duration_sec: tuple[float, float] = (6.0, 20.0)
    pitch_abs_max_rad: float = 1.25
    frame_sampling: str = "haar_so3"
    source_label_protocol: str = "axis_specific_prior"
    include_correlated_cases: bool = True
    include_true_source_offsets: bool = True
    whiten_main_sources: bool = False
    bias_protocols: tuple[str, ...] = ("none", "known_rest", "unanchored_stress")
    corruption_model: str = "left_tangent_orientation"
    extra_ood_suite: bool = True
    replication_cases: int = 200
    ood_cases: int = 1000
    regime_weights: dict[str, float] | None = None
    simulator_overrides: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if abs(sum(self.split_fractions) - 1.0) > 1e-9 or any(f <= 0 for f in self.split_fractions):
            raise ConfigError("split_fractions must be positive and sum to 1.")
        if self.whiten_main_sources:
            raise ConfigError("The main dataset must not be whitened (use the separate replication suite).")
        if self.frame_sampling != "haar_so3":
            raise ConfigError("Only frame_sampling='haar_so3' is implemented.")
        if self.source_label_protocol != "axis_specific_prior":
            raise ConfigError("Only source_label_protocol='axis_specific_prior' is implemented.")
        if self.corruption_model not in ("left_tangent_orientation", "right_tangent_body"):
            raise ConfigError("corruption_model must be left_tangent_orientation or right_tangent_body.")
        if self.n_parent_cases < 1 or self.variants_per_parent < 1:
            raise ConfigError("n_parent_cases and variants_per_parent must be >= 1.")


@dataclass(frozen=True)
class FeaturesCfg:
    fourier: bool = True
    chebyshev: bool = True
    chebyshev_degree: int = 15
    wavelet: bool = True
    wavelet_name: str = "db4"
    wavelet_boundary: str = "symmetric"
    covariance: bool = True
    edmd: bool = False
    edmd_dictionary: str = "linear_delay"
    geometry: bool = True
    metadata: bool = True
    raw_cnn: bool = False
    raw_length: int = 512
    welch: bool = False
    n_raw_points: int = 16
    fit_global_statistics_on: str = "train_only"
    normalization: str = "robust"
    pca_components: int | None = None

    def __post_init__(self) -> None:
        if self.fit_global_statistics_on != "train_only":
            raise ConfigError("Global feature statistics must be fit on the training split only.")
        if self.normalization not in ("robust", "standard"):
            raise ConfigError("normalization must be 'robust' or 'standard'.")


@dataclass(frozen=True)
class SSACfg:
    implementations: tuple[str, ...] = ("legacy", "quaternion_mssa")
    max_window_samples: int = 512
    window_seconds: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0, 2.0)
    window_fractions: tuple[float, ...] = (0.05, 0.1, 0.2)
    rank_candidates: tuple[int, ...] = (1, 2, 4, 6, 8, 12, 16, 32)


@dataclass(frozen=True)
class PolicyCfg:
    initial_mode: str = "categorical_portfolio"  # "categorical_portfolio" | "hybrid"
    encoder_hidden: tuple[int, ...] = (256, 128)
    embedding_dim: int = 128
    layer_norm: bool = False
    hybrid_latent_action: str = "unsquashed_gaussian"
    optimizer_menu: tuple[str, ...] = ("pso", "de")
    recipe_menu: tuple[str, ...] = DEFAULT_RECIPES
    ssa_implementations: tuple[str, ...] = ("legacy", "quaternion_mssa")
    learn_ssa: bool = True
    learn_init: bool = True
    learn_bias_mode: bool = False
    continuous_loss_weights: bool = False
    portfolio: str = "default"  # "default" or a path to a YAML list of entries
    top_k: int = 1

    def __post_init__(self) -> None:
        if self.initial_mode not in ("categorical_portfolio", "hybrid"):
            raise ConfigError("policy.initial_mode must be categorical_portfolio or hybrid.")
        if self.hybrid_latent_action != "unsquashed_gaussian":
            raise ConfigError("Only the unsquashed Gaussian latent action is implemented (exact likelihood).")
        for name in self.optimizer_menu:
            if name not in OPTIMIZER_SPECS:
                raise ConfigError(f"Unknown optimizer in menu: {name!r}")


@dataclass(frozen=True)
class SourcePriorCfg:
    enabled: bool = False
    full_innovation_covariance: bool = True
    checkpoint: str | None = None
    order: int = 8
    hidden: int = 128
    max_epochs: int = 40
    patience: int = 5
    seed: int = 0

    def __post_init__(self) -> None:
        if not self.full_innovation_covariance:
            raise ConfigError("The prior requires a full (3x3) innovation covariance.")


@dataclass(frozen=True)
class TrainingCfg:
    algorithm: str = "contextual_bandit_ppo"
    gamma: float = 0.0
    rollout_size: int = 256
    minibatch_size: int = 64
    update_epochs: int = 4
    learning_rate: float = 3e-4
    clip_ratio: float = 0.2
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.01
    gradient_norm_cap: float = 1.0
    max_updates: int = 40
    validation_every: int = 5
    checkpoint_every: int = 5
    validation_cases: int = 256
    supported_training_track: str = "independent_or_valid_prior"
    pilot_unique_training_groups: int = 256
    pilot_configurations: int = 16
    pilot_solver_seeds: int = 2
    max_rss_calls_initial: int = 10000
    bc_temperature: float = 0.5
    warm_start_epochs: int = 60
    warm_start_lr: float = 1e-3
    freeze_encoder: bool = False
    target_kl: float = 0.05
    advantage_normalization: bool = True

    def __post_init__(self) -> None:
        if self.algorithm != "contextual_bandit_ppo":
            raise ConfigError("Only contextual_bandit_ppo is implemented.")
        if self.gamma != 0.0:
            raise ConfigError("The contextual bandit uses discount 0.")


@dataclass(frozen=True)
class BudgetCfg:
    work_units_per_case: int = 4000
    count_all_restarts: bool = True
    count_preprocessing_separately: bool = True
    max_seconds_per_run: float | None = 120.0
    max_objective_calls: int | None = 200000
    max_total_runs: int | None = None
    max_total_hours: float | None = None

    def __post_init__(self) -> None:
        if not self.count_all_restarts or not self.count_preprocessing_separately:
            raise ConfigError("Budget accounting must count all restarts and report preprocessing separately.")


@dataclass(frozen=True)
class EvaluationCfg:
    physical_labels_required: bool = True
    frame_equivalence_metric: str = "optional_declared_24_group"
    no_target_affine_alignment: bool = True
    outer_training_seeds: tuple[int, ...] = (42, 43, 44)
    validation_solver_seeds: tuple[int, ...] = (101, 102, 103)
    final_test_locked: bool = True
    bootstrap_resamples: int = 2000

    def __post_init__(self) -> None:
        if not self.no_target_affine_alignment:
            raise ConfigError("The primary metric forbids target affine alignment.")


_REWARD_ALIASES = {"logarithm_floor": "log_floor", "source_scale_floor_rad": "source_scale_floor_rad", "clean_observer_weight": "clean_observer_weight"}


@dataclass(frozen=True)
class ExperimentConfig:
    schema_version: str = SCHEMA_VERSION
    master_seed: int = 42
    run: RunCfg = field(default_factory=RunCfg)
    geometry: GeometryCfg = field(default_factory=GeometryCfg)
    dataset: DatasetCfg = field(default_factory=DatasetCfg)
    features: FeaturesCfg = field(default_factory=FeaturesCfg)
    ssa: SSACfg = field(default_factory=SSACfg)
    policy: PolicyCfg = field(default_factory=PolicyCfg)
    source_prior: SourcePriorCfg = field(default_factory=SourcePriorCfg)
    training: TrainingCfg = field(default_factory=TrainingCfg)
    budget: BudgetCfg = field(default_factory=BudgetCfg)
    reward: RewardConfig = field(default_factory=RewardConfig)
    evaluation: EvaluationCfg = field(default_factory=EvaluationCfg)

    # ---- construction ------------------------------------------------------------------------------------------------
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ExperimentConfig":
        data = dict(data)
        if data.get("schema_version", SCHEMA_VERSION) != SCHEMA_VERSION:
            raise ConfigError(f"Unsupported schema_version {data.get('schema_version')!r}; expected {SCHEMA_VERSION}.")
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ConfigError(f"Unknown top-level config key(s): {sorted(unknown)}")

        def tup(section: dict, *names: str) -> dict:
            for name in names:
                if name in section and isinstance(section[name], list):
                    section[name] = tuple(section[name])
            return section

        def sect(name: str, klass: type, tuple_keys: tuple[str, ...] = (), aliases: Mapping[str, str] | None = None):
            raw = dict(data.get(name) or {})
            tup(raw, *tuple_keys)
            return _build(klass, raw, name, aliases)

        policy_raw = dict(data.get("policy") or {})
        # Appendix C spells a few keys differently.
        if "optimizer_menu" in policy_raw and isinstance(policy_raw["optimizer_menu"], str):
            policy_raw["optimizer_menu"] = (policy_raw["optimizer_menu"],)
        ssa_raw = dict(data.get("ssa") or {})
        ssa_raw.setdefault("implementations", ("legacy", "quaternion_mssa"))
        dataset_raw = dict(data.get("dataset") or {})
        if "n_parent_cases" in dataset_raw:
            dataset_raw["n_parent_cases"] = int(dataset_raw["n_parent_cases"])
        features_raw = dict(data.get("features") or {})
        if isinstance(features_raw.get("wavelet"), str):  # Appendix C: `wavelet: db4`
            features_raw["wavelet_name"] = features_raw.pop("wavelet")
            features_raw.setdefault("wavelet", True)
        if isinstance(features_raw.get("fourier"), bool) is False and "fourier" in features_raw:
            raise ConfigError("features.fourier must be a boolean.")
        if "chebyshev_degree" in features_raw and "chebyshev" not in features_raw:
            features_raw["chebyshev"] = int(features_raw["chebyshev_degree"]) > 0
        training_raw = dict(data.get("training") or {})
        training_raw.pop("hybrid_latent_action", None)
        reward_raw = dict(data.get("reward") or {})
        for old, new in _REWARD_ALIASES.items():
            if old in reward_raw and old != new:
                reward_raw[new] = reward_raw.pop(old)
        if "cost_weight" in reward_raw and "cost_ref" not in reward_raw:
            reward_raw["cost_ref"] = 4000.0
        evaluation_raw = dict(data.get("evaluation") or {})
        evaluation_raw.pop("rms_success_rad", None)
        evaluation_raw.pop("frame_success_deg", None)
        evaluation_raw.pop("evaluation_success", None)
        return cls(
            schema_version=SCHEMA_VERSION,
            master_seed=int(data.get("master_seed", 42)),
            run=_build(RunCfg, data.get("run"), "run"),
            geometry=_build(GeometryCfg, data.get("geometry"), "geometry"),
            dataset=_build(DatasetCfg, tup(dataset_raw, "split_fractions", "sampling_hz", "duration_sec", "bias_protocols"), "dataset"),
            features=_build(FeaturesCfg, features_raw, "features"),
            ssa=_build(SSACfg, tup(ssa_raw, "implementations", "window_seconds", "window_fractions", "rank_candidates"), "ssa", {"max_window_samples": "max_window_samples"}),
            policy=_build(PolicyCfg, tup(policy_raw, "encoder_hidden", "optimizer_menu", "recipe_menu", "ssa_implementations"), "policy"),
            source_prior=_build(SourcePriorCfg, data.get("source_prior"), "source_prior"),
            training=_build(TrainingCfg, training_raw, "training"),
            budget=_build(BudgetCfg, data.get("budget"), "budget"),
            reward=_build(RewardConfig, reward_raw, "reward"),
            evaluation=_build(EvaluationCfg, tup(evaluation_raw, "outer_training_seeds", "validation_solver_seeds"), "evaluation"),
        )

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        source = Path(path)
        try:
            data = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise ConfigError(f"{source}: invalid YAML: {exc}") from exc
        if not isinstance(data, dict):
            raise ConfigError(f"{source}: top level must be a mapping.")
        return cls.from_dict(data)

    # ---- views ---------------------------------------------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        def convert(value: Any) -> Any:
            if isinstance(value, tuple):
                return [convert(v) for v in value]
            if isinstance(value, dict):
                return {k: convert(v) for k, v in value.items()}
            return value

        return convert(asdict(self))

    def config_hash(self) -> str:
        return sha256_hex(canonical_json(self.to_dict()))[:16]

    def resume_hash(self) -> str:
        """Identity for checkpoint compatibility: everything that changes the learning problem, but NOT how long a run
        lasts or where it writes (so ``max_updates`` can be raised when resuming)."""

        d = self.to_dict()
        d.pop("run", None)
        d.pop("evaluation", None)
        for key in ("max_updates", "validation_every", "checkpoint_every", "validation_cases", "pilot_unique_training_groups", "max_rss_calls_initial"):
            d["training"].pop(key, None)
        for key in ("max_total_runs", "max_total_hours"):
            d["budget"].pop(key, None)
        return sha256_hex(canonical_json(d))[:16]

    def action_schema(self) -> ActionSchema:
        return ActionSchema(
            optimizers=tuple(self.policy.optimizer_menu),
            recipes=tuple(self.policy.recipe_menu),
            ssa_implementations=tuple(self.policy.ssa_implementations),
            learn_ssa=self.policy.learn_ssa,
            learn_init=self.policy.learn_init,
            continuous_loss_weights=self.policy.continuous_loss_weights,
            learn_bias_mode=self.policy.learn_bias_mode,
            work_units=int(self.budget.work_units_per_case),
        )

    def runner_config(self) -> RunnerConfig:
        return RunnerConfig(
            device="cpu",
            max_seconds=self.budget.max_seconds_per_run,
            max_objective_calls=self.budget.max_objective_calls,
            torch_threads=self.run.torch_threads,
        )

    def n_workers(self) -> int:
        import os

        if self.run.workers > 0:
            return int(self.run.workers)
        return max(1, min(32, (os.cpu_count() or 4) - 2))

    def run_dir(self) -> Path:
        return Path(self.run.output_root) / self.run.name

    def write_resolved(self, directory: str | Path) -> Path:
        from rss_hpe.checkpoint import atomic_write_json

        name = "resolved_config.json" if self.reward.track == "strict" else "resolved_config_eq.json"
        return atomic_write_json(Path(directory) / name, {"config_hash": self.config_hash(), "config": self.to_dict()})
