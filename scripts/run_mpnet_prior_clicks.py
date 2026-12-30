"""Run one temporal MPNet student with strictly prior training clicks.

From the repository root, run python -u scripts/run_mpnet_prior_clicks.py.
Add --check to audit the actual artifacts without starting a fit or writing files.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from tqdm import tqdm

from mpnet_prior_clicks import PriorClicks, check_validation_features, timestamps
from run_pairwise_weight_comparison import checked_evaluation, compare_students
from run_ranker_loss_comparison import completed_summary, preflight
from mindrec.config import load_config
from mindrec.pipeline import ranker_train
from mindrec.pipeline.ensemble import _sha256
from mindrec.pipeline.evaluate import _load_model, run_evaluate
from mindrec.pipeline.pairwise_ensemble import _context_hash, _write_json
from mindrec.pipeline.ranker_validation import evaluate_mean_impression_auc
from mindrec.utils import load_json, resolve_device, teacher_artifact_root


BASELINE = "configs/mind_large_temporal_mpnet_p1_pairwise_w075.yaml"
EVIDENCE = Path("runs/mind_large_pairwise_w075_comparison_v1")
ROOT = Path("runs/mind_large_temporal_mpnet_p1_prior_clicks_v1")


def verify_inputs(original, proc):
    evidence = load_json(EVIDENCE / "context.json")
    marker = load_json(EVIDENCE / "mpnet_evaluation.json")
    if original != evidence["configs"]["mpnet"] or _context_hash(evidence) != marker["experiment"]:
        raise ValueError("The original MPNet configuration or experiment record changed.")
    teacher = teacher_artifact_root(original)
    files = [proc / name for name in ("train_behaviors.parquet", "item_click_counts.json",
                                       "val_pairs.parquet", "val_impressions.parquet")]
    files.extend(teacher / name for name in ("model.pt", "item_teacher_emb.npy"))
    expected = {path: evidence["inputs"][path.as_posix()] for path in files}
    context = evidence["baseline_context"]
    for name in ("news.parquet", "id_maps.json"):
        expected[proc / name] = context["data_artifacts"][name]["sha256"]
    selection = context["baseline_selection"]
    search = Path(selection["path"])
    expected[search] = selection["sha256"]
    embeddings = teacher / "item_ranker_base_emb.npy"
    members = load_json(search)["selection_context"]["members"]
    expected[embeddings] = next(m["item_embeddings"]["sha256"] for m in members
                                if Path(m["item_embeddings"]["path"]) == embeddings)
    baseline = Path("runs") / original["run_name"]
    expected[baseline / "ranker/best.pt"] = marker["checkpoint"]
    expected[baseline / "eval/ranker_eval_val.json"] = marker["evaluation"]
    for path, digest in tqdm(expected.items(), desc="Verify baseline inputs", unit="file"):
        if _sha256(path) != digest:
            raise ValueError(f"Input differs from the retained MPNet experiment: {path}")
    return marker


def validation_days(proc, cutoff):
    behavior = pd.read_parquet(proc / "val_behaviors.parquet", columns=["impression_id", "time"])
    ids = pd.read_parquet(proc / "val_impressions.parquet", columns=["impression_id"])
    if not np.array_equal(behavior["impression_id"], ids["impression_id"]):
        raise ValueError("Cannot align validation timestamps with candidate rows.")
    days = timestamps(behavior["time"]).astype("datetime64[D]")
    if not np.array_equal(np.unique(days), np.datetime64(cutoff, "D") + np.arange(2)):
        raise ValueError("Expected exactly the two validation dates starting at the cutoff.")
    return days


def train_student(cfg, index, baseline_stats):
    # The historical comparison fingerprints the shared trainer and sampler.
    # Scope this adapter to this single-process fit, leaving both files intact.
    mine = ranker_train.build_teacher_hard_negative_pairs

    def mine_with_prior_counts(**kwargs):
        beh = kwargs["beh"]
        if not np.array_equal(timestamps(beh["time"]).astype(np.int64), index.impression_times):
            raise ValueError("The training rows do not match the click index.")
        pairs, stats = mine(**kwargs)
        for key in ("n_groups", "n_selected_rows", "n_hard_negatives", "n_random_negatives"):
            if stats[key] != baseline_stats[key]:
                raise ValueError(f"Sampling drift from the retained MPNet run: {key}")
        stats["prior_clicks"] = index.apply(pairs, kwargs["min_item_train_clicks_for_warm"])
        print("Training feature audit", stats["prior_clicks"], flush=True)
        return pairs, stats

    with patch.object(ranker_train, "build_teacher_hard_negative_pairs", mine_with_prior_counts):
        ranker_train.run_train_ranker(cfg)


def daily_auc(cfg, proc, impressions, days, report):
    device = resolve_device(cfg["ranker"]["device"])
    model, base, _ = _load_model(cfg, proc, device, load_teacher_item=False)
    selection = cfg["ranker"]["checkpoint_selection"]
    batches = {k: selection[k] for k in ("score_batch_size", "item_encoding_batch_size",
                                         "impression_batch_size")}
    results = {}
    for day in np.unique(days):
        results[str(day)] = evaluate_mean_impression_auc(
            model, base, impressions.iloc[np.flatnonzero(days == day)], device,
            description=f"{cfg['run_name']} {day}", **batches)
    n = sum(row["n_impressions"] for row in results.values())
    auc = sum(row["auc"] * row["n_impressions"] for row in results.values()) / n
    if (n != report["slices"]["overall"]["n_impressions"]
            or sum(row["n_candidates"] for row in results.values()) != report["n_scored_pairs"]
            or not math.isclose(auc, report["ranking"]["auc"], rel_tol=0, abs_tol=1e-6)):
        raise ValueError("Daily validation scores do not reconcile with the full evaluation.")
    return results


def compare(original, cfg, proc, days):
    comparison = compare_students(original, cfg)
    reports = [load_json(Path("runs") / c["run_name"] / "eval/ranker_eval_val.json")
               for c in (original, cfg)]
    slices = {}
    for name, left in reports[0]["slices"].items():
        if name != "cold_user" and not name.startswith("impressions_with_clicked_popularity_bucket__"):
            continue
        right = reports[1]["slices"][name]
        if left["n_impressions"] != right["n_impressions"]:
            raise ValueError(f"Validation slice changed: {name}")
        slices[name] = dict(n_impressions=left["n_impressions"], baseline=left["auc"],
                            candidate=right["auc"], delta=right["auc"] - left["auc"])
    comparison["slice_auc"] = slices
    impressions = pd.read_parquet(proc / "val_impressions.parquet")
    a, b = [daily_auc(c, proc, impressions, days, r) for c, r in zip((original, cfg), reports)]
    comparison["daily_auc"] = {
        day: dict(n_impressions=row["n_impressions"], baseline=row["auc"],
                  candidate=b[day]["auc"], delta=b[day]["auc"] - row["auc"])
        for day, row in a.items()}
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify data and baseline only")
    args = parser.parse_args()
    original = load_config(BASELINE)
    cfg = deepcopy(original)
    cfg["run_name"] = ROOT.name
    cfg["ranker"]["training_click_counts"] = "strictly_prior"
    preflight(cfg)
    data = cfg["data"]
    proc = Path(data["processed_root"]) / data["dataset_name"]
    marker = verify_inputs(original, proc)
    baseline, report = checked_evaluation(original)
    print(f"Retained MPNet validation AUC {report['ranking']['auc']:.8f}", flush=True)
    scripts = Path(__file__).resolve().parent
    code = [scripts / name for name in ("mpnet_prior_clicks.py", "run_mpnet_prior_clicks.py",
                                         "run_pairwise_weight_comparison.py", "run_ranker_loss_comparison.py")]
    code.extend((scripts.parent / "src/mindrec").rglob("*.py"))
    context = dict(config=cfg, baseline=marker, validation_times=_sha256(proc / "val_behaviors.parquet"),
                   code={p.relative_to(scripts.parent).as_posix(): _sha256(p) for p in code})
    owner = ROOT / "context.json"
    if ROOT.exists() and (not owner.is_file() or load_json(owner) != context):
        raise ValueError(f"Preserving existing outputs with missing or different provenance at {ROOT}.")
    cutoff = data["temporal_validation"]["validation_start"]
    days = validation_days(proc, cutoff)
    totals = load_json(proc / "item_click_counts.json")
    check_validation_features(proc, totals, data["min_item_train_clicks_for_warm"])
    trained = (ROOT / "ranker/train_summary.json").exists()
    if args.check or not trained:
        index = PriorClicks.read(proc / "train_behaviors.parquet", totals, cutoff)
        print(f"Verified {sum(totals.values()):,} training clicks and {len(days):,} validation impressions.")
    if args.check:
        return
    if not ROOT.exists():
        ROOT.mkdir(parents=True)
        _write_json(owner, context)
    if not trained:
        print("Training one MPNet student. Interrupted fits restart at epoch 1.", flush=True)
        train_student(cfg, index, baseline["hard_negative_sampling"])
    summary = completed_summary(cfg)
    audit = summary["hard_negative_sampling"]["prior_clicks"]
    state = dict(context=_context_hash(context), checkpoint=_sha256(ROOT / "ranker/best.pt"))
    evaluation = ROOT / "eval/ranker_eval_val.json"
    evaluated = ROOT / "evaluation.json"
    if not evaluated.exists():
        run_evaluate(cfg)
        checked_evaluation(cfg)
        _write_json(evaluated, {**state, "evaluation": _sha256(evaluation)})
    if load_json(evaluated) != {**state, "evaluation": _sha256(evaluation)}:
        raise ValueError("The completed checkpoint or evaluation changed.")
    path = ROOT / "comparison.json"
    if not path.exists():
        result = compare(original, cfg, proc, days)
        _write_json(path, {**result, "prior_clicks": audit, "inputs": load_json(evaluated)})
    result = load_json(path)
    if result["inputs"] != load_json(evaluated):
        raise ValueError("Comparison belongs to a different checkpoint.")
    print(f"MPNet validation AUC {result['candidate_ranking']['auc']:.8f} "
          f"(change {result['delta']['auc']:+.8f}). Full comparison saved to {path}")


if __name__ == "__main__":
    main()
