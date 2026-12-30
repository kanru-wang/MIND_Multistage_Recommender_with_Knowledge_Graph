"""Training-only article popularity for the temporal MPNet experiment."""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tqdm import tqdm

from mindrec.data.item_age import MIND_TIME_FORMAT


def timestamps(values):
    parsed = pd.to_datetime(values, format=MIND_TIME_FORMAT, errors="raise")
    if pd.isna(parsed).any():
        raise ValueError("Missing impression timestamp.")
    return parsed.to_numpy(dtype="datetime64[s]")


@dataclass
class PriorClicks:
    impression_times: np.ndarray
    clicks: dict[str, np.ndarray]

    @classmethod
    def read(cls, path: Path, totals: dict[str, int], cutoff: str):
        # Read original clicks, including impressions the negative miner skips.
        # Flatten one batch at a time so the full candidate pool never enters RAM.
        source = pq.ParquetFile(path)
        times = []
        events = defaultdict(list)
        columns = ["time", "cand_news_id", "cand_label"]
        with tqdm(total=source.metadata.num_rows, desc="Index training clicks", unit="impr") as bar:
            for batch in source.iter_batches(batch_size=32768, columns=columns):
                time, articles, labels = batch.columns
                ts = timestamps(time.to_pandas()).astype(np.int64)
                if np.any(ts >= np.datetime64(cutoff, "s").astype(np.int64)):
                    raise ValueError("Training history crosses the validation cutoff.")
                times.append(ts)
                if not pc.list_value_length(articles).equals(pc.list_value_length(labels)):
                    raise ValueError("Mismatched candidate and label lengths.")
                positive = pc.equal(pc.list_flatten(labels), 1)
                ids = pc.filter(pc.list_flatten(articles), positive)
                rows = pc.filter(pc.list_parent_indices(labels), positive)
                for article, second in zip(ids.to_pylist(), ts[rows.to_numpy()].tolist()):
                    events[article].append(second)
                bar.update(len(batch))
        if {key: len(v) for key, v in events.items()} != totals:
            raise ValueError("Click events disagree with frozen training totals.")
        return cls(np.concatenate(times), {k: np.sort(v) for k, v in events.items()})

    def apply(self, pairs: pd.DataFrame, threshold: int) -> dict:
        # The miner numbers impressions by input position and may emit rows out
        # of order. Group only for lookup and write counts back by row position.
        rows = pairs["impression_idx"].to_numpy()
        if not len(rows) or rows.min() < 0 or rows.max() >= len(self.impression_times):
            raise ValueError("Invalid training impression positions.")
        counts = np.zeros(len(rows), dtype=np.int64)
        groups = pairs.groupby("news_id", sort=False).indices
        for article, positions in tqdm(groups.items(), desc="Look up prior clicks", unit="article"):
            history = self.clicks.get(article)
            if history is not None:
                # Left insertion excludes every click at t, even in another impression.
                times = self.impression_times[rows[positions]]
                counts[positions] = np.searchsorted(history, times, side="left")
        old = pairs["item_clicks"].to_numpy()
        if np.any(counts + pairs["label"].to_numpy() > old):
            raise ValueError("Prior counts cannot include the current click.")
        cold = counts < threshold
        audit = {
            "training_impressions": len(self.impression_times),
            "training_clicks": sum(map(len, self.clicks.values())),
            "sampled_rows": len(rows),
            "count_changed": int(np.count_nonzero(counts != old)),
            "cold_flag_changed": int(np.count_nonzero(cold != pairs["is_new_item"].to_numpy())),
            "zero_prior_clicks": int(np.count_nonzero(counts == 0)),
        }
        pairs["item_clicks"] = counts.astype(float)
        pairs["item_clicks_log1p"] = np.log1p(counts)
        # The existing student consumes this flag for both the ID embedding
        # gate and the cold-user OR cold-item distillation weight.
        pairs["is_new_item"] = cold.astype(np.int64)
        return audit


def check_validation_features(proc: Path, totals: dict[str, int], threshold: int):
    """Verify both checkpoint selectors against the same frozen fit-period counts."""
    keys = pa.array(list(totals))
    values = pa.array(list(totals.values()))
    for filename, grouped in [("val_impressions.parquet", True), ("val_pairs.parquet", False)]:
        source = pq.ParquetFile(proc / filename)
        prefix = "cand_" if grouped else ""
        columns = [prefix + k for k in ("news_id", "item_clicks_log1p", "is_new_item")]
        with tqdm(total=source.metadata.num_rows, desc=f"Check {filename}", unit="row") as bar:
            for batch in source.iter_batches(batch_size=16384, columns=columns):
                ids, logs, cold = [pc.list_flatten(x) if grouped else x for x in batch.columns]
                indices = pc.index_in(ids, value_set=keys)
                counts = pc.fill_null(pc.take(values, indices), 0).to_numpy()
                if (not np.allclose(logs.to_numpy(), np.log1p(counts), rtol=1e-7, atol=0)
                        or not np.array_equal(cold.to_numpy(), counts < threshold)):
                    raise ValueError(f"{filename} does not use frozen training popularity.")
                bar.update(len(batch))
