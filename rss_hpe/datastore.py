"""Read access to a generated dataset with a hard separation between public observers and private truth.

``observer(case_id)`` only ever opens ``observer/<case_id>.npz``; ``truth(case_id)`` is the only door to
``truth/<case_id>.npz`` and is used exclusively by the reward evaluator, the source-prior trainer and the evaluation
code. Manifest labels (regime, support, split) are sampler/evaluation metadata, never policy inputs.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable, Sequence

from rss_hpe.records import CaseTruth, ObserverRecord
from rss_hpe.simulator.dataset_io import DatasetError, read_manifest, read_observer, read_truth

SPLIT_ORDER = ("train", "val", "test", "replication", "ood")
SUPPORT_VALUES = ("supported", "ambiguous", "unsupported")


class DatasetStore:
    def __init__(self, root: str | Path, *, cache_size: int = 64):
        self.root = Path(root)
        self.manifest = read_manifest(self.root)
        self._rows: dict[str, dict[str, Any]] = {r["case_id"]: r for r in self.manifest["cases"]}
        self._order = sorted(
            self._rows, key=lambda c: (SPLIT_ORDER.index(self._rows[c]["split"]) if self._rows[c]["split"] in SPLIT_ORDER else 99, self._rows[c]["parent_id"], self._rows[c]["variant_id"], c)
        )
        self._global_index = {c: i for i, c in enumerate(sorted(self._rows, key=lambda c: (self._rows[c]["suite"], self._rows[c]["parent_id"], self._rows[c]["variant_id"])))}
        self._observers: OrderedDict[str, ObserverRecord] = OrderedDict()
        self._cache_size = int(cache_size)

    # ---- identity ----------------------------------------------------------------------------------------------------
    @property
    def dataset_id(self) -> str:
        return str(self.manifest["dataset_id"])

    def __len__(self) -> int:
        return len(self._rows)

    def case_ids_all(self) -> list[str]:
        """Case ids in a fixed global order (used to derive per-case solver seeds)."""

        return sorted(self._global_index, key=self._global_index.get)

    def global_index(self, case_id: str) -> int:
        return self._global_index[case_id]

    # ---- selection (manifest metadata; sampler / evaluation use only) --------------------------------------------------
    def row(self, case_id: str) -> dict[str, Any]:
        return self._rows[case_id]

    def case_ids(
        self,
        split: str | None = None,
        *,
        support: str | Sequence[str] | None = None,
        regimes: Iterable[str] | None = None,
        suite: str | None = None,
    ) -> list[str]:
        supports = {support} if isinstance(support, str) else (set(support) if support is not None else None)
        wanted = set(regimes) if regimes is not None else None
        out = []
        for cid in self._order:
            r = self._rows[cid]
            if split is not None and r["split"] != split:
                continue
            if suite is not None and r["suite"] != suite:
                continue
            if supports is not None and r["support"] not in supports:
                continue
            if wanted is not None and r["regime"] not in wanted:
                continue
            out.append(cid)
        return out

    def parent_ids(self, split: str) -> list[int]:
        return sorted({int(self._rows[c]["parent_id"]) for c in self.case_ids(split)})

    # ---- data access ---------------------------------------------------------------------------------------------------
    def content_hash(self, case_id: str) -> str:
        """Observer content hash recorded at generation time (equals ``ObserverRecord.content_hash()``)."""

        try:
            return str(self._rows[case_id]["observer_sha256"])
        except KeyError as exc:
            raise DatasetError(f"Unknown case id {case_id!r}") from exc

    def observer(self, case_id: str) -> ObserverRecord:
        cached = self._observers.get(case_id)
        if cached is not None:
            self._observers.move_to_end(case_id)
            return cached
        record = read_observer(self.root, case_id)
        self._observers[case_id] = record
        if len(self._observers) > self._cache_size:
            self._observers.popitem(last=False)
        return record

    def truth(self, case_id: str) -> CaseTruth:
        return read_truth(self.root, case_id)
