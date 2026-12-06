"""Asset (method/dataset/task) action handlers for the fake graph."""

from __future__ import annotations

from typing import Any


class AssetActionsMixin:
    """PAPER_* / *_PAPERS handlers for methods, datasets and tasks, plus method trends."""

    def _paper_assets(
        self,
        paper_id: str,
        mapping: dict[str, list[str]],
        names: dict[str, str],
        predicate: str,
    ) -> list[dict[str, Any]]:
        paper = self.papers[paper_id]
        rows = []
        for asset_id in mapping.get(paper_id, []):
            value = {
                "name": names[asset_id],
                "source_kind": "synthetic",
                "confidence_band": "fixture",
                "evidence_texts": [f"Synthetic evidence for {names[asset_id]}."],
                "sources": [self._source(paper_id)],
            }
            rows.append(
                self._record(
                    paper_id,
                    predicate,
                    asset_id,
                    value,
                    [paper_id],
                    year=paper["year"],
                    title=paper["title"],
                )
            )
        return rows

    def _asset_papers(
        self,
        asset_id: str,
        mapping: dict[str, list[str]],
        predicate: str,
        params: dict[str, Any],
    ) -> list[dict[str, Any]]:
        rows = []
        for paper_id, asset_ids in mapping.items():
            if asset_id not in asset_ids:
                continue
            paper = self.papers[paper_id]
            if params.get("year_from") and paper["year"] < params["year_from"]:
                continue
            if params.get("year_to") and paper["year"] > params["year_to"]:
                continue
            value = {
                "name": paper["title"],
                "title": paper["title"],
                "source_kind": "synthetic",
                "confidence_band": "fixture",
                "evidence_texts": [f"Synthetic evidence for {paper['title']}."],
                "sources": [self._source(paper_id)],
            }
            rows.append(
                self._record(
                    asset_id,
                    predicate,
                    paper_id,
                    value,
                    [paper_id],
                    year=paper["year"],
                    title=paper["title"],
                )
            )
        return sorted(rows, key=lambda row: (-row["year"], row["title"]))

    def _paper_methods(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        return self._paper_assets(params["paper_id"], self.paper_methods, self.methods, "USES_METHOD")

    def _method_papers(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        return self._asset_papers(params["method_id"], self.paper_methods, "METHOD_USED_BY_PAPER", params)

    def _paper_datasets(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        return self._paper_assets(params["paper_id"], self.paper_datasets, self.datasets, "EVALUATED_ON")

    def _dataset_papers(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        return self._asset_papers(params["dataset_id"], self.paper_datasets, "DATASET_USED_BY_PAPER", params)

    def _paper_tasks(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        return self._paper_assets(params["paper_id"], self.paper_tasks, self.tasks, "ADDRESSES_TASK")

    def _task_papers(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        return self._asset_papers(params["task_id"], self.paper_tasks, "TASK_ADDRESSED_BY_PAPER", params)

    def _method_trends(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        rows = []
        for method_id, method_name in self.methods.items():
            paper_ids = []
            for paper_id, method_ids in self.paper_methods.items():
                paper = self.papers[paper_id]
                if method_id not in method_ids:
                    continue
                if params.get("year_from") and paper["year"] < params["year_from"]:
                    continue
                if params.get("year_to") and paper["year"] > params["year_to"]:
                    continue
                paper_ids.append(paper_id)
            if not paper_ids:
                continue
            value = {
                "name": method_name,
                "metric": "distinct_paper_count",
                "metric_value": len(paper_ids),
                "sources": [self._source(paper_id) for paper_id in paper_ids[:5]],
            }
            rows.append(
                self._record(
                    "method-trends",
                    "RANKED_METHOD_BY_PAPER_COUNT",
                    method_id,
                    value,
                    paper_ids[:5],
                )
            )
        return sorted(rows, key=lambda row: (-row["value"]["metric_value"], row["value"]["name"]))
