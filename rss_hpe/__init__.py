"""RSS hyperparameter estimator (HPE): learns which RSS configuration to run for an observer recording.

The package is additive. It imports the legacy ``rss`` package (geometry, losses, solvers, SSA) and never
modifies it; the legacy entry points ``python -m rss ...`` keep their behaviour. The estimator is exposed through
``python -m rss_hpe <command>``.
"""

from __future__ import annotations

__version__ = "0.1.0"
SCHEMA_VERSION = "rss_hpe_v1"
