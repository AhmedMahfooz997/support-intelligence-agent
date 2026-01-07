from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from pipeline.ingestion import load_streaming_hf_dataset, take_n
from pipeline.features import extract_features_and_labels
from pipeline.modeling import train_models, score
from pipeline.outputs import compute_composite_risk, write_outputs

def main():
    p = argparse.ArgumentParser(description="Support Intelligence Phase 8 pipeline (batch).")
    p.add_argument("--n_train", type=int, default=2000, help="Number of streaming rows for training (demo).")
    p.add_argument("--n_score", type=int, default=1000, help="Number of streaming rows for scoring (demo).")
    p.add_argument("--out", type=str, default="outputs", help="Output directory.")
    p.add_argument("--week", type=str, default="2026-W01", help="Reporting week label.")
    args = p.parse_args()

    ds = load_streaming_hf_dataset()

    train_rows = take_n(ds, args.n_train)
    # streaming iterable is consumed; reload for scoring
    ds2 = load_streaming_hf_dataset()
    score_rows = take_n(ds2, args.n_score)

    # Build training feature table
    train_feats = []
    for r in train_rows:
        fr = extract_features_and_labels(r)
        if fr:
            d = fr.__dict__.copy()
            # optional: include content if present in the dataset row
            d["content"] = (r.get("content") or "")
            train_feats.append(d)
    df_train = pd.DataFrame(train_feats)

    models = train_models(df_train)

    # Build scoring feature table (same schema)
    score_feats = []
    for r in score_rows:
        fr = extract_features_and_labels(r, long_resolution_percentile_threshold_hours=models.long_resolution_threshold_75)
        if fr:
            d = fr.__dict__.copy()
            d["content"] = (r.get("content") or "")
            score_feats.append(d)
    df_score = pd.DataFrame(score_feats)
    df_scored = score(df_score, models)
    df_scored["week"] = args.week

    df_ticket = compute_composite_risk(df_scored)

    out_dir = Path(args.out)
    paths = write_outputs(df_ticket, out_dir)

    print("Wrote outputs:")
    for k,v in paths.items():
        print(f"- {k}: {v}")

if __name__ == "__main__":
    main()
