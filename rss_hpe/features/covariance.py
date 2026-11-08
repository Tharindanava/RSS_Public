"""Per-record covariance descriptors (design Sec. 5.5, first operation).

Quaternion time samples are treated as snapshots: ``C_q = (Q - Qbar)^T (Q - Qbar) / (N - 1)`` for the four channels and
its 3x3 vector-part block. These are *descriptive* statistics of one recording: temporal autocorrelation reduces the
effective number of independent samples, so nothing here is a confidence estimate. Eigenvalues, ratios, relative gaps
and rank summarise how hard the record is; signed covariance entries and the sign-invariant projector ``u u^T`` of the
dominant eigenvector keep the orientation information that magnitude-only invariants discard. Raw eigenvector signs are
never exposed, and the projector is flagged unavailable when the leading eigenvalue is nearly repeated (its direction is
then not identifiable).

Dataset-level PCA is a different operation: it is fitted on training features only and lives in
``FittedFeatureStats``.
"""

from __future__ import annotations

import numpy as np

REPEATED_EIG_RTOL = 0.05  # (l1 - l2) / l1 below this => the dominant eigenvector is not identifiable
RANK_RTOL = 1e-3  # eigenvalues above RANK_RTOL * l1 count towards the rank estimate
LOG_FLOOR = 1e-20
TRACE_FLOOR = 1e-18  # total variance below which a block is "silent"


def _block_names(prefix: str, dim: int) -> tuple[str, ...]:
    pairs = [(i, j) for i in range(dim) for j in range(i, dim)]
    return (
        *(f"{prefix}/log10_eig{i + 1}" for i in range(dim)),
        *(f"{prefix}/ratio{i + 1}1" for i in range(1, dim)),
        *(f"{prefix}/gap{i + 1}{i + 2}" for i in range(dim - 1)),
        f"{prefix}/eff_rank",
        f"{prefix}/rank_est",
        f"{prefix}/log10_trace",
        *(f"{prefix}/cov{i}{j}" for i, j in pairs),
        *(f"{prefix}/proj{i}{j}" for i, j in pairs),
    )


def covariance_feature_names() -> tuple[str, ...]:
    return (*_block_names("covariance/q4", 4), *_block_names("covariance/v3", 3))


def _block(cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dim = cov.shape[0]
    iu = np.triu_indices(dim)
    n_eig = dim
    n_unique = iu[0].size
    size = n_eig + (dim - 1) + (dim - 1) + 3 + 2 * n_unique
    vals = np.zeros(size)
    avail = np.zeros(size, dtype=bool)
    w, v = np.linalg.eigh(cov)
    w = np.maximum(w[::-1], 0.0)
    lead = v[:, -1]
    trace = float(w.sum())
    o = 0
    cov_off = n_eig + 2 * (dim - 1) + 3
    vals[cov_off : cov_off + n_unique] = cov[iu]
    avail[cov_off : cov_off + n_unique] = True
    if trace <= TRACE_FLOOR:
        return vals, avail
    vals[o : o + n_eig] = np.log10(np.maximum(w, LOG_FLOOR))
    avail[o : o + n_eig] = True
    o += n_eig
    vals[o : o + dim - 1] = w[1:] / w[0]
    avail[o : o + dim - 1] = True
    o += dim - 1
    vals[o : o + dim - 1] = (w[:-1] - w[1:]) / trace
    avail[o : o + dim - 1] = True
    o += dim - 1
    vals[o] = trace**2 / float(np.sum(w**2))
    vals[o + 1] = float(np.count_nonzero(w > RANK_RTOL * w[0]))
    vals[o + 2] = np.log10(max(trace, LOG_FLOOR))
    avail[o : o + 3] = True
    proj_off = cov_off + n_unique
    if (w[0] - w[1]) > REPEATED_EIG_RTOL * w[0]:  # otherwise the leading direction is not identifiable
        vals[proj_off : proj_off + n_unique] = np.outer(lead, lead)[iu]
        avail[proj_off : proj_off + n_unique] = True
    return vals, avail


def covariance_features(qc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Descriptors of the 4x4 quaternion and 3x3 vector-part covariance of the centred record ``qc [N, 4]``."""

    cov = qc.T @ qc / max(qc.shape[0] - 1, 1)
    v4, a4 = _block(cov)
    v3, a3 = _block(cov[1:, 1:])
    return np.concatenate((v4, v3)), np.concatenate((a4, a3))
