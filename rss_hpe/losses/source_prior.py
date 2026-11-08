"""Frozen joint autoregressive Gaussian source prior (design Sec. 8.7, Eq. 8.9-8.10).

For source angles ``theta`` (``[3, N]`` per candidate) the prior is the conditional Gaussian

    mu_n, Sigma_n = P_zeta(theta_{n-1:n-p}, c),   Sigma_n = L_n L_n^T + eps I,   e_n = theta_n - mu_n,
    ell_prior = 1/(N-p) sum_{n=p}^{N-1} [ 0.5 e_n^T Sigma_n^{-1} e_n + 0.5 log det Sigma_n ]

with a FULL ``3 x 3`` lower-triangular ``L_n`` (softplus diagonal), so genuine residual cross-correlation is allowed.
The constant ``1.5 log(2 pi)`` is dropped (as in Eq. 8.10), so the NLL can be negative. The context ``c`` is only
``[log fs, log duration]``: nothing else about the recording reaches the prior.

Numerics. The network is a GELU MLP ``(3p + 2) -> 128 -> 128 -> 9``; inputs are standardised with TRAINING statistics
stored in the checkpoint. The mean uses a residual-to-previous-sample parameterisation ``mu_n = theta_{n-1} + d * f(x)``
and the factor is ``L = diag(d) L~`` where ``d`` is the TRAINING std of one-step increments per axis; both only rescale
the network outputs (the family of Gaussians is unchanged). Scatter matrices are formed in float64 and factorised with
``torch.linalg.cholesky_ex`` on the final ``Sigma`` (so the ``eps I`` part is handled exactly); the quadratic form uses
``solve_triangular`` and ``log det = 2 sum log diag(chol)``.

The model is Euclidean on the angles as given: ``S`` may contain WRAPPED Euler angles, a wrap jump is simply an
(unlikely, hence penalised) large innovation. This is the declared first restricted model (no circular likelihood).

The prior is trained on clean TRAINING sources only, then frozen: :meth:`JointARPrior.freeze` disables parameter
gradients (gradients w.r.t. ``S`` still flow) and it is never refit per candidate.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import copy
import itertools
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as functional

from rss_hpe import geometry as geo
from rss_hpe.geometry_torch import source_angles_torch
from rss_hpe.losses.statistics import MIN_SAMPLES, gimbal_valid, signal_validity
from rss_hpe.records import canonical_json, sha256_hex
from rss_hpe.rng import derive_int_seed

PRIOR_FORMAT = "rss_hpe_source_prior_v1"
MIN_STEPS = 8  # at least this many AR steps (N - order) are required for a valid NLL
_SOFTPLUS_ONE = math.log(math.e - 1.0)  # softplus(_SOFTPLUS_ONE) == 1


# --------------------------------------------------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class PriorConfig:
    order: int = 8
    hidden: int = 128
    n_hidden: int = 2  # hidden layers; 2 gives (3p+2) -> hidden -> hidden -> 9
    eps: float = 1e-6  # Sigma = L L^T + eps I, rad^2 (an innovation std floor of 1 mrad)
    window_len: int = 256  # training window length in samples
    dtype: str = "float64"  # dtype of the MLP only; covariances and Cholesky solves are always float64

    def __post_init__(self) -> None:
        for name in ("order", "hidden", "n_hidden", "window_len"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 1:
                raise ValueError(f"PriorConfig.{name} must be an integer >= 1.")
            object.__setattr__(self, name, int(value))
        if not (isinstance(self.eps, (int, float)) and math.isfinite(float(self.eps)) and float(self.eps) > 0.0):
            raise ValueError("PriorConfig.eps must be finite and > 0.")
        object.__setattr__(self, "eps", float(self.eps))
        if self.dtype not in ("float32", "float64"):
            raise ValueError("PriorConfig.dtype must be 'float32' or 'float64'.")
        if self.window_len < self.order + MIN_STEPS:
            raise ValueError("PriorConfig.window_len must be at least order + 8.")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PriorConfig":
        """Strict construction: unknown keys raise; missing keys take defaults."""

        allowed = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - allowed)
        if unknown:
            raise ValueError(f"Unknown PriorConfig fields: {unknown}.")
        return cls(**dict(data))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------------------------------------------------
# the prior
# --------------------------------------------------------------------------------------------------------------------
class JointARPrior(nn.Module):
    """Joint AR(p) Gaussian prior with a learned mean and full innovation covariance (see module docstring)."""

    def __init__(self, config: PriorConfig | None = None) -> None:
        super().__init__()
        self.config = config or PriorConfig()
        cfg = self.config
        in_dim = 3 * cfg.order + 2
        layers: list[nn.Module] = [nn.Linear(in_dim, cfg.hidden), nn.GELU()]
        for _ in range(cfg.n_hidden - 1):
            layers += [nn.Linear(cfg.hidden, cfg.hidden), nn.GELU()]
        head = nn.Linear(cfg.hidden, 9)
        layers.append(head)
        self.net = nn.Sequential(*layers)
        with torch.no_grad():
            head.weight.mul_(0.1)
            head.bias.zero_()
            head.bias[3:6] = _SOFTPLUS_ONE  # start at L = diag(d): N(theta_{n-1}, d^2 I)
        self.net.to(dtype=getattr(torch, cfg.dtype))
        zeros3, ones3 = torch.zeros(3, dtype=torch.float64), torch.ones(3, dtype=torch.float64)
        self.register_buffer("angle_mean", zeros3.clone())
        self.register_buffer("angle_std", ones3.clone())
        self.register_buffer("inc_std", 0.01 * ones3.clone())
        self.register_buffer("ctx_mean", torch.zeros(2, dtype=torch.float64))
        self.register_buffer("ctx_std", torch.ones(2, dtype=torch.float64))
        self._frozen = False
        self.extra: dict[str, Any] = {}  # free-form checkpoint metadata (not part of the identity)

    # -- state -----------------------------------------------------------------------------------------------------
    @property
    def order(self) -> int:
        return self.config.order

    @property
    def frozen(self) -> bool:
        return self._frozen

    @property
    def device(self) -> torch.device:
        return self.angle_mean.device

    def freeze(self) -> "JointARPrior":
        """Disable parameter gradients and switch to eval mode. Gradients w.r.t. the input ``S`` still flow."""

        self.requires_grad_(False)
        self.eval()
        self._frozen = True
        return self

    def train(self, mode: bool = True) -> "JointARPrior":
        return super().train(False if getattr(self, "_frozen", False) else mode)

    def set_standardisation(
        self,
        angle_mean: Any,
        angle_std: Any,
        inc_std: Any,
        ctx_mean: Any,
        ctx_std: Any,
    ) -> None:
        """Store TRAINING input/output scales (float64). Stds must be positive and finite."""

        values = {
            "angle_mean": (angle_mean, 3),
            "angle_std": (angle_std, 3),
            "inc_std": (inc_std, 3),
            "ctx_mean": (ctx_mean, 2),
            "ctx_std": (ctx_std, 2),
        }
        for name, (value, size) in values.items():
            tensor = torch.as_tensor(np.asarray(value, dtype=np.float64), dtype=torch.float64).reshape(size)
            if not bool(torch.isfinite(tensor).all()) or (name.endswith("std") and bool((tensor <= 0).any())):
                raise ValueError(f"Invalid standardisation {name}.")
            getattr(self, name).copy_(tensor.to(self.angle_mean.device))

    @property
    def identity(self) -> str:
        return prior_identity(self)

    # -- context ---------------------------------------------------------------------------------------------------
    @staticmethod
    def context(fs: float, n_samples: int) -> torch.Tensor:
        """The ONLY side information the prior sees: ``[log fs, log duration]`` with duration ``N / fs`` seconds."""

        if not (math.isfinite(float(fs)) and float(fs) > 0.0) or int(n_samples) < 1:
            raise ValueError("fs must be finite and > 0 and n_samples >= 1.")
        return torch.tensor([math.log(float(fs)), math.log(int(n_samples) / float(fs))], dtype=torch.float64)

    # -- core ------------------------------------------------------------------------------------------------------
    def _params(
        self, S: torch.Tensor, ctx: torch.Tensor, step_index: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``mu [P,M,3]``, ``L [P,M,3,3]`` and targets ``[P,M,3]`` of an angle batch ``S [P,3,N]``, ``M = N - p``
        (or ``len(step_index)`` when a deterministic subset of the AR steps is requested)."""

        p = self.order
        batch, _, n = S.shape
        window = S.unfold(-1, p + 1, 1)  # [P, 3, M, p + 1]
        if step_index is not None:
            window = window[:, :, step_index, :]
        steps = window.shape[2]
        target = window[..., p].transpose(1, 2)  # [P, M, 3]
        history = window[..., :p].flip(-1).permute(0, 2, 3, 1)  # [P, M, p, 3], lag 1 first
        features = ((history - self.angle_mean) / self.angle_std).reshape(batch, steps, 3 * p)
        context = ((ctx - self.ctx_mean) / self.ctx_std).unsqueeze(1).expand(batch, steps, 2)
        out = self.net(torch.cat((features, context), dim=-1).to(self.net[0].weight.dtype)).to(torch.float64)
        mu = history[:, :, 0, :] + self.inc_std * out[..., 0:3]
        diagonal = self.inc_std * functional.softplus(out[..., 3:6])
        off = out[..., 6:9] * self.inc_std[[1, 2, 2]]  # L_10, L_20, L_21 (row scale of the target axis)
        zero = torch.zeros_like(diagonal[..., 0])
        chol = torch.stack(
            (
                torch.stack((diagonal[..., 0], zero, zero), dim=-1),
                torch.stack((off[..., 0], diagonal[..., 1], zero), dim=-1),
                torch.stack((off[..., 1], off[..., 2], diagonal[..., 2]), dim=-1),
            ),
            dim=-2,
        )
        return mu, chol, target

    def covariance(self, chol: torch.Tensor) -> torch.Tensor:
        eye = torch.eye(3, dtype=chol.dtype, device=chol.device)
        return chol @ chol.transpose(-1, -2) + self.config.eps * eye

    def _step_nll(
        self, S: torch.Tensor, ctx: torch.Tensor, step_index: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-step NLL ``[P, M]`` and a ``[P]`` bool of factorisations that succeeded."""

        mu, chol, target = self._params(S, ctx, step_index)
        sigma = self.covariance(chol)
        factor, info = torch.linalg.cholesky_ex(sigma)
        ok = (info == 0).all(dim=-1)
        residual = (target - mu).unsqueeze(-1)
        solved = torch.linalg.solve_triangular(factor, residual, upper=False)
        quadratic = (solved * solved).sum(dim=(-2, -1))
        log_det = 2.0 * torch.log(torch.diagonal(factor, dim1=-2, dim2=-1)).sum(dim=-1)
        return 0.5 * quadratic + 0.5 * log_det, ok

    def innovation_params(self, S: torch.Tensor, fs: float) -> dict[str, torch.Tensor]:
        """``mu``, ``L``, ``Sigma``, ``target`` of every step for a ``[P, 3, N]`` batch (diagnostics and tests)."""

        S3 = self._batch(S)[0].to(device=self.device, dtype=torch.float64)
        ctx = self.context(fs, S3.shape[-1]).to(self.device).expand(S3.shape[0], 2)
        mu, chol, target = self._params(S3, ctx)
        return {"mu": mu, "L": chol, "Sigma": self.covariance(chol), "target": target}

    @staticmethod
    def _batch(S: torch.Tensor) -> tuple[torch.Tensor, bool]:
        if S.ndim == 2 and S.shape[0] == 3:
            return S.unsqueeze(0), True
        if S.ndim == 3 and S.shape[1] == 3:
            return S, False
        raise ValueError("S must have shape [P, 3, N] or [3, N].")

    def nll(self, S: torch.Tensor, fs: float, max_steps: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """``(ell_prior[P], valid[P])``: Eq. 8.10 for candidate angles ``S [P, 3, N]`` (or ``[3, N]``), float64.

        ``max_steps`` evaluates the NLL on at most that many EVENLY SPACED autoregressive steps (a fixed, deterministic
        subsample, identical for every candidate), making the cost independent of the record length; ``None`` uses every step.

        Differentiable w.r.t. ``S``. ``valid`` is False (and the value NaN) for non-finite or collapsed sources,
        factorisation failures, or records with fewer than ``p + 8`` samples. ``S`` may contain wrapped Euler angles.
        """

        S3, squeeze = self._batch(S)
        caller_device = S3.device
        S3 = S3.to(device=self.device, dtype=torch.float64)
        n = S3.shape[-1]
        valid = signal_validity(S3, min_samples=max(MIN_SAMPLES, self.order + MIN_STEPS))
        if n - self.order < MIN_STEPS:
            valid = torch.zeros_like(valid)
            value = torch.full((S3.shape[0],), float("nan"), dtype=torch.float64, device=S3.device)
        else:
            safe = torch.where(valid[:, None, None], S3, torch.zeros_like(S3))
            ctx = self.context(fs, n).to(S3.device).expand(S3.shape[0], 2)
            step_index = None
            if max_steps is not None and n - self.order > int(max_steps):
                step_index = torch.linspace(0, n - self.order - 1, int(max_steps), device=S3.device).round().long().unique()
            steps, ok = self._step_nll(safe, ctx, step_index)
            valid = valid & ok
            value = steps.mean(dim=-1)
        value = torch.where(valid, value, torch.full_like(value, float("nan"))).to(caller_device)
        valid = valid.to(caller_device)  # results live where the caller's angles live (the prior may sit elsewhere)
        return (value[0], valid[0]) if squeeze else (value, valid)

    def forward(self, S: torch.Tensor, fs: float) -> tuple[torch.Tensor, torch.Tensor]:
        return self.nll(S, fs)


# --------------------------------------------------------------------------------------------------------------------
# identity and checkpoints
# --------------------------------------------------------------------------------------------------------------------
def prior_identity(prior: JointARPrior) -> str:
    """sha256 of the config, every weight and the stored standardisation (buffers)."""

    parts: list[bytes | str] = [canonical_json(prior.config.to_dict())]
    for name, tensor in sorted(prior.state_dict().items()):
        array = np.ascontiguousarray(tensor.detach().cpu().numpy())
        parts += [name, str(array.dtype), str(array.shape), array.tobytes()]
    return sha256_hex(*parts)


def save_prior(path: str | os.PathLike[str], prior: JointARPrior, extra: Mapping[str, Any] | None = None) -> str:
    """Atomically write a FROZEN-prior checkpoint and return its identity. ``extra`` must be JSON-serialisable."""

    payload = {
        "format": PRIOR_FORMAT,
        "config": prior.config.to_dict(),
        "state_dict": {k: v.detach().cpu().clone() for k, v in prior.state_dict().items()},
        "prior_identity": prior_identity(prior),
        "frozen": True,
        "extra_json": canonical_json(dict(extra or {})),
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, target)
    return str(payload["prior_identity"])


def load_prior(path: str | os.PathLike[str], device: str | torch.device = "cpu") -> JointARPrior:
    """Load a checkpoint as a frozen prior; the stored identity must match the recomputed one."""

    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if payload.get("format") != PRIOR_FORMAT:
        raise ValueError(f"Not a source-prior checkpoint (format {payload.get('format')!r}).")
    if payload.get("frozen") is not True:
        raise ValueError("Source-prior checkpoints must be frozen.")
    prior = JointARPrior(PriorConfig.from_dict(payload["config"]))
    prior.load_state_dict(payload["state_dict"], strict=True)
    if prior_identity(prior) != payload["prior_identity"]:
        raise ValueError("Source-prior checkpoint is corrupt: identity does not match its weights.")
    prior.extra = json.loads(payload.get("extra_json", "{}"))
    return prior.freeze().to(device)


# --------------------------------------------------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------------------------------------------------
def _prepare_sources(sources: Iterable[tuple[np.ndarray, float]], min_len: int, name: str) -> list[tuple[np.ndarray, float]]:
    prepared: list[tuple[np.ndarray, float]] = []
    for index, (theta, fs) in enumerate(sources):
        array = np.asarray(theta, dtype=np.float64)
        if array.ndim != 2 or array.shape[1] != 3 or not np.isfinite(array).all():
            raise ValueError(f"{name}[{index}] must be finite with shape [N, 3].")
        if not (math.isfinite(float(fs)) and float(fs) > 0.0):
            raise ValueError(f"{name}[{index}] needs a finite fs > 0.")
        if array.shape[0] < min_len:
            raise ValueError(f"{name}[{index}] has {array.shape[0]} samples; at least {min_len} are required.")
        prepared.append((array, float(fs)))
    if not prepared:
        raise ValueError(f"{name} must not be empty.")
    return prepared


def fit_standardisation(sources: Sequence[tuple[np.ndarray, float]]) -> dict[str, np.ndarray]:
    """TRAINING statistics: angle mean/std, one-step increment std per axis and ``[log fs, log duration]`` mean/std."""

    angles = np.concatenate([theta for theta, _ in sources], axis=0)
    increments = np.concatenate([np.diff(theta, axis=0) for theta, _ in sources], axis=0)
    contexts = np.asarray([[math.log(fs), math.log(len(theta) / fs)] for theta, fs in sources])
    ctx_std = contexts.std(axis=0)
    return {
        "angle_mean": angles.mean(axis=0),
        "angle_std": np.maximum(angles.std(axis=0), 1e-6),
        "inc_std": np.maximum(increments.std(axis=0), 1e-6),
        "ctx_mean": contexts.mean(axis=0),
        "ctx_std": np.where(ctx_std < 1e-6, 1.0, ctx_std),
    }


def train_source_prior(
    train_sources: Sequence[tuple[np.ndarray, float]],
    val_sources: Sequence[tuple[np.ndarray, float]],
    config: PriorConfig | None = None,
    *,
    seed: int = 0,
    device: str | torch.device = "cpu",
    max_epochs: int = 60,
    patience: int = 8,
    batch_size: int = 32,
    steps_per_epoch: int = 50,
    lr: float = 2e-3,
    weight_decay: float = 1e-5,
    grad_clip: float = 5.0,
    n_val_windows: int = 4,
) -> tuple[JointARPrior, dict[str, Any]]:
    """Fit the prior by Adam on the NLL of random windows of CLEAN TRAINING sources ``(theta[N, 3], fs)``.

    A batch is ``batch_size`` windows of ``W = min(config.window_len, shortest source)`` samples; the context of a
    window is that of its whole source (``log fs``, ``log N / fs``), matching inference on full records. Early
    stopping monitors the NLL on fixed, evenly spaced validation windows (``n_val_windows`` per validation source);
    the best weights are restored. Returns ``(prior, history)``; the prior is NOT frozen (call ``freeze()``).
    """

    cfg = config or PriorConfig()
    train = _prepare_sources(train_sources, cfg.order + MIN_STEPS, "train_sources")
    val = _prepare_sources(val_sources, cfg.order + MIN_STEPS, "val_sources")
    window = min(cfg.window_len, min(len(theta) for theta, _ in train + val))
    dev = torch.device(device)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(derive_int_seed(int(seed), 1, stream="prior"))
        prior = JointARPrior(cfg)
    stats = fit_standardisation(train)
    prior.set_standardisation(**stats)
    prior.to(dev)
    optimiser = torch.optim.AdamW(prior.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    rng = np.random.default_rng(derive_int_seed(int(seed), 2, stream="prior"))

    def context_of(theta: np.ndarray, fs: float) -> list[float]:
        return [math.log(fs), math.log(len(theta) / fs)]

    train_contexts = np.asarray([context_of(theta, fs) for theta, fs in train])

    def sample_batch() -> tuple[torch.Tensor, torch.Tensor]:
        chosen = rng.integers(0, len(train), size=int(batch_size))
        starts = [int(rng.integers(0, len(train[i][0]) - window + 1)) for i in chosen]
        batch = np.stack([train[i][0][s : s + window] for i, s in zip(chosen, starts)], axis=0)  # [B, W, 3]
        return (
            torch.as_tensor(batch, dtype=torch.float64, device=dev).transpose(1, 2),
            torch.as_tensor(train_contexts[chosen], dtype=torch.float64, device=dev),
        )

    val_windows, val_contexts = [], []
    for theta, fs in val:
        starts = np.unique(np.round(np.linspace(0, len(theta) - window, int(n_val_windows))).astype(int))
        for start in starts:
            val_windows.append(theta[start : start + window])
            val_contexts.append(context_of(theta, fs))
    val_tensor = torch.as_tensor(np.stack(val_windows), dtype=torch.float64, device=dev).transpose(1, 2)
    val_ctx = torch.as_tensor(np.asarray(val_contexts), dtype=torch.float64, device=dev)

    history: dict[str, Any] = {
        "epoch": [],
        "train_nll": [],
        "val_nll": [],
        "settings": {
            "seed": int(seed),
            "max_epochs": int(max_epochs),
            "patience": int(patience),
            "batch_size": int(batch_size),
            "steps_per_epoch": int(steps_per_epoch),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "grad_clip": float(grad_clip),
            "window": int(window),
            "n_train_sources": len(train),
            "n_val_sources": len(val),
            "config": cfg.to_dict(),
        },
    }
    best_state = copy.deepcopy(prior.state_dict())
    best, wait, steps_done = math.inf, 0, 0
    with torch.no_grad():
        history["initial_val_nll"] = float(prior._step_nll(val_tensor, val_ctx)[0].mean())  # before any update
    history["stopped_early"] = False
    for epoch in range(int(max_epochs)):
        prior.train()
        running = []
        for _ in range(int(steps_per_epoch)):
            windows, ctx = sample_batch()
            loss = prior._step_nll(windows, ctx)[0].mean()
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("Non-finite training NLL in train_source_prior.")
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(prior.parameters(), float(grad_clip))
            optimiser.step()
            running.append(float(loss.detach()))
            steps_done += 1
        prior.eval()
        with torch.no_grad():
            val_nll = float(prior._step_nll(val_tensor, val_ctx)[0].mean())
        history["epoch"].append(epoch)
        history["train_nll"].append(float(np.mean(running)))
        history["val_nll"].append(val_nll)
        if val_nll < best - 1e-9:
            best, wait = val_nll, 0
            best_state = copy.deepcopy(prior.state_dict())
            history["best_epoch"] = epoch
        else:
            wait += 1
            if wait >= int(patience):
                history["stopped_early"] = True
                break
    prior.load_state_dict(best_state)
    prior.eval()
    history["best_val_nll"] = best
    history["n_steps"] = steps_done
    history["standardisation"] = {k: np.asarray(v).tolist() for k, v in stats.items()}
    return prior, history


# --------------------------------------------------------------------------------------------------------------------
# axis-symmetric control
# --------------------------------------------------------------------------------------------------------------------
class AxisSymmetricPrior:
    """Linear AR(p) prior with IDENTICAL dynamics on every axis and independent innovations (no axis structure).

    One coefficient vector and one innovation variance are fitted on the pooled axes of the training sources, with a zero
    intercept. The NLL is therefore exactly invariant to any permutation and sign flip of the three source COLUMNS.
    It is a control: such a prior shares the axis-exchange ambiguity of Eq. 1.3 and cannot identify the frame.
    """

    frozen = True

    def __init__(self, coefficients: np.ndarray, variance: float, eps: float) -> None:
        self.coefficients = torch.as_tensor(np.asarray(coefficients, dtype=np.float64))
        self.variance = float(variance)
        self.eps = float(eps)
        self.order = int(self.coefficients.numel())

    def nll(self, S: torch.Tensor, fs: float) -> tuple[torch.Tensor, torch.Tensor]:
        squeeze = S.ndim == 2
        S3 = (S.unsqueeze(0) if squeeze else S).to(torch.float64)
        p = self.order
        valid = signal_validity(S3, min_samples=max(MIN_SAMPLES, p + MIN_STEPS))
        window = S3.unfold(-1, p + 1, 1)  # [P, 3, M, p + 1]
        prediction = (window[..., :p].flip(-1) * self.coefficients.to(S3.device)).sum(dim=-1)
        residual = window[..., p] - prediction
        sigma2 = self.variance + self.eps
        value = (0.5 * (residual * residual).sum(dim=1) / sigma2 + 1.5 * math.log(sigma2)).mean(dim=-1)
        value = torch.where(valid, value, torch.full_like(value, float("nan")))
        return (value[0], valid[0]) if squeeze else (value, valid)

    def freeze(self) -> "AxisSymmetricPrior":
        return self


def fit_axis_symmetric_prior(
    train_sources: Sequence[tuple[np.ndarray, float]], order: int = 8, eps: float = 1e-6
) -> AxisSymmetricPrior:
    sources = _prepare_sources(train_sources, order + MIN_STEPS, "train_sources")
    rows, targets = [], []
    for theta, _ in sources:
        for axis in range(3):
            x = theta[:, axis]
            lagged = np.stack([x[order - k : len(x) - k] for k in range(1, order + 1)], axis=1)
            rows.append(lagged)
            targets.append(x[order:])
    design, response = np.concatenate(rows), np.concatenate(targets)
    coefficients = np.linalg.lstsq(design, response, rcond=None)[0]
    variance = float(np.mean((response - design @ coefficients) ** 2))
    return AxisSymmetricPrior(coefficients, variance, eps)


def axis_symmetric_control(
    train_sources: Sequence[tuple[np.ndarray, float]],
    cases: Iterable[tuple[np.ndarray, float, np.ndarray]],
    *,
    order: int = 8,
    eps: float = 1e-6,
    n_random: int = 20,
    seed: int = 0,
) -> dict[str, Any]:
    """Fit an axis-symmetric prior and report that it cannot rank signed-permuted frames.

    Returns ``{"prior", "ranking" (validate_frame_ranking report), "column_permutation_gap"}`` where the gap is the
    largest ``|NLL(S) - NLL(P S)|`` over the 48 signed column permutations ``P`` and all cases at the TRUE frame
    (exactly zero up to round-off for this prior).
    """

    cases = list(cases)
    prior = fit_axis_symmetric_prior(train_sources, order, eps)
    gap = 0.0
    for q_r, fs, a_true in cases:
        q = torch.as_tensor(np.asarray(q_r, dtype=np.float64))
        S = source_angles_torch(q, torch.as_tensor(np.asarray(a_true, dtype=np.float64)))
        base = float(prior.nll(S, fs)[0])
        for perm in itertools.permutations(range(3)):
            for signs in itertools.product((-1.0, 1.0), repeat=3):
                mapped = S[list(perm)] * torch.tensor(signs, dtype=torch.float64)[:, None]
                gap = max(gap, abs(float(prior.nll(mapped, fs)[0]) - base))
    ranking = validate_frame_ranking(prior, cases, n_random=n_random, seed=seed)
    return {"prior": prior, "ranking": ranking, "column_permutation_gap": gap}


# --------------------------------------------------------------------------------------------------------------------
# frame-ranking validation
# --------------------------------------------------------------------------------------------------------------------
def _nll_of_frames(prior: Any, q_r: torch.Tensor, fs: float, frames: np.ndarray, chunk: int = 32) -> np.ndarray:
    """NLL (NaN where invalid, including gimbal-singular decodes) of ``[K, 3, 3]`` frames, evaluated in chunks."""

    out = np.full(len(frames), np.nan)
    frames_t = torch.as_tensor(frames, dtype=torch.float64)
    with torch.no_grad():
        for start in range(0, len(frames), chunk):
            block = frames_t[start : start + chunk]
            S = source_angles_torch(q_r, block)
            value, valid = prior.nll(S, fs)
            valid = valid.cpu() & gimbal_valid(S).cpu()
            out[start : start + chunk] = np.where(valid.numpy(), value.cpu().numpy(), np.nan)
    return out


TIE_TOLERANCE = 1e-9  # nats; differences below this count as exact ties (e.g. data-symmetric sign flips)


def _summarise(margins: list[np.ndarray], lowest: list[bool], lowest_or_tied: list[bool], n_invalid: int) -> dict[str, Any]:
    pooled = np.concatenate(margins) if margins else np.zeros(0)
    wins = (pooled > TIE_TOLERANCE) + 0.5 * (np.abs(pooled) <= TIE_TOLERANCE)
    return {
        "n_cases": len(lowest),
        "n_comparisons": int(pooled.size),
        "n_invalid_alternatives": int(n_invalid),
        "frac_true_lowest": float(np.mean(lowest)) if lowest else float("nan"),
        "frac_true_lowest_or_tied": float(np.mean(lowest_or_tied)) if lowest_or_tied else float("nan"),
        "auc": float(np.mean(wins)) if pooled.size else float("nan"),
        "median_margin": float(np.median(pooled)) if pooled.size else float("nan"),
        "mean_margin": float(np.mean(pooled)) if pooled.size else float("nan"),
    }


def validate_frame_ranking(
    prior: Any,
    cases: Iterable[tuple[np.ndarray, float, np.ndarray]],
    *,
    n_random: int = 20,
    n_perturb: Sequence[float] = (0.05, 0.2),
    seed: int = 0,
) -> dict[str, Any]:
    """Does the prior NLL rank the TRUE frame first? ``cases`` are ``(q_r[N,4], fs, A_true)``.

    Alternative classes per case: ``signed_permutations`` (the 23 other proper signed permutations ``G A_true``),
    ``haar_random`` (``n_random`` Haar frames) and ``perturb_<delta>`` (``n_random`` frames ``Exp(delta u) A_true`` with a
    random unit axis ``u`` and geodesic size ``delta`` radians). ``signed_permutations`` is additionally split into
    ``axis_permutations`` (20 off-diagonal ``G``) and ``sign_flips`` (the 3 diagonal ``G``): for sources whose law is
    symmetric under ``theta -> -theta`` a zero-mean prior cannot, even in principle, tell the true frame from a sign flip.
    Per class: ``frac_true_lowest`` (cases where the true NLL is lower than every valid alternative by more than
    ``TIE_TOLERANCE`` nats), ``frac_true_lowest_or_tied`` (lowest up to ties), ``auc`` (probability that the true NLL
    is below an alternative of the same case, ties 0.5), ``median_margin``/``mean_margin`` of ``NLL_alt - NLL_true``
    (nats, positive favours the truth) and counts. Invalid alternatives (including gimbal-singular decodes) are
    excluded and counted, never scored. ``prior`` needs ``nll(S, fs) -> (value, valid)`` only; it is never modified.
    """

    rng = np.random.default_rng(derive_int_seed(int(seed), stream="prior"))
    group = geo.signed_permutation_group()
    non_identity = [g for g in group if not np.allclose(g, np.eye(3))]
    classes = ["signed_permutations", "haar_random"] + [f"perturb_{float(d):g}" for d in n_perturb]
    sub_classes = ["axis_permutations", "sign_flips"]  # split of signed_permutations: off-diagonal G vs diagonal G
    diagonal = np.asarray([bool(np.allclose(g, np.diag(np.diag(g)))) for g in non_identity])
    names = classes + sub_classes
    margins: dict[str, list[np.ndarray]] = {name: [] for name in names}
    lowest: dict[str, list[bool]] = {name: [] for name in names}
    lowest_or_tied: dict[str, list[bool]] = {name: [] for name in names}
    invalid = {name: 0 for name in names}
    n_cases = n_true_invalid = 0
    for q_r, fs, a_true in cases:
        n_cases += 1
        a_true = geo.require_so3(np.asarray(a_true, dtype=np.float64), atol=1e-6)
        q = torch.as_tensor(np.asarray(q_r, dtype=np.float64), dtype=torch.float64)
        alternatives: dict[str, np.ndarray] = {
            "signed_permutations": np.stack([g @ a_true for g in non_identity]),
            "haar_random": np.stack([geo.haar_so3(rng) for _ in range(int(n_random))]),
        }
        for delta in n_perturb:
            axes = rng.standard_normal((int(n_random), 3))
            axes /= np.linalg.norm(axes, axis=1, keepdims=True)
            alternatives[f"perturb_{float(delta):g}"] = np.stack([geo.exp_so3(float(delta) * u) @ a_true for u in axes])
        sizes = [len(alternatives[name]) for name in classes]
        values = _nll_of_frames(prior, q, float(fs), np.concatenate([a_true[None]] + [alternatives[n] for n in classes]))
        true_value, rest = values[0], values[1:]
        if not np.isfinite(true_value):
            n_true_invalid += 1
            continue
        offset = 0
        for name, size in zip(classes, sizes):
            alt = rest[offset : offset + size]
            offset += size
            groups = {name: alt}
            if name == "signed_permutations":
                groups["axis_permutations"] = alt[~diagonal]
                groups["sign_flips"] = alt[diagonal]
            for group_name, values_ in groups.items():
                ok = np.isfinite(values_)
                invalid[group_name] += int((~ok).sum())
                if ok.any():
                    margins[group_name].append(values_[ok] - true_value)
                    lowest[group_name].append(bool(true_value < values_[ok].min() - TIE_TOLERANCE))
                    lowest_or_tied[group_name].append(bool(true_value <= values_[ok].min() + TIE_TOLERANCE))
    report: dict[str, Any] = {
        name: _summarise(margins[name], lowest[name], lowest_or_tied[name], invalid[name]) for name in names
    }
    report["n_cases"] = n_cases
    report["n_true_invalid"] = n_true_invalid
    return report
