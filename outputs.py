from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

def compute_composite_risk(df_scored: pd.DataFrame, w_es=0.35, w_lr=0.35, w_ro=0.30) -> pd.DataFrame:
    df = df_scored.copy()
    df["composite_risk"] = (
        w_es * df["p_escalation"] + w_lr * df["p_long_resolution"] + w_ro * df["p_reopen"]
    )
    # buckets aligned with analyst usability
    df["risk_bucket"] = pd.cut(
        df["composite_risk"],
        bins=[-np.inf, 0.33, 0.66, np.inf],
        labels=["Low", "Medium", "High"],
    )
    return df

def weekly_summary(df_ticket: pd.DataFrame, week_col: str = "week") -> pd.DataFrame:
    g = df_ticket.groupby(week_col, dropna=False)
    out = g.agg(
        total_tickets=("issue_id", "count"),
        avg_composite_risk=("composite_risk", "mean"),
        pct_high_risk=("risk_bucket", lambda s: (s == "High").mean()),
        pct_medium_risk=("risk_bucket", lambda s: (s == "Medium").mean()),
    ).reset_index()
    return out

def scenario_simulation(df_ticket: pd.DataFrame, n=2000, seed=42) -> pd.DataFrame:
    """
    Lightweight Monte Carlo layer for BI: simulate weekly 'cost' based on high-risk volume.
    This is intentionally simple; replace with your Phase 7 simulation if present in notebook.
    """
    rng = np.random.default_rng(seed)

    # Define per-ticket cost distributions (illustrative)
    # High risk -> higher expected and variance
    costs = {
        "Low": (5, 2),
        "Medium": (15, 8),
        "High": (40, 25),
    }

    rows = []
    for week, grp in df_ticket.groupby("week"):
        # simulate
        mu = grp["risk_bucket"].map(lambda b: costs[str(b)][0]).to_numpy()
        sd = grp["risk_bucket"].map(lambda b: costs[str(b)][1]).to_numpy()
        sims = rng.normal(loc=mu, scale=sd, size=(n, len(grp))).clip(min=0).sum(axis=1)

        rows.append({
            "week": week,
            "expected_cost": float(sims.mean()),
            "p95_cost": float(np.percentile(sims, 95)),
            "p99_cost": float(np.percentile(sims, 99)),
        })

    return pd.DataFrame(rows).sort_values("week")

def write_outputs(df_ticket: pd.DataFrame, out_dir: Path) -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)

    ticket_path = out_dir / "ticket_level_scores.csv"
    weekly_path = out_dir / "weekly_risk_summary.csv"
    sim_path = out_dir / "scenario_simulation.csv"

    df_ticket.to_csv(ticket_path, index=False)
    weekly_summary(df_ticket).to_csv(weekly_path, index=False)
    scenario_simulation(df_ticket).to_csv(sim_path, index=False)

    return {
        "ticket_level_scores": ticket_path,
        "weekly_risk_summary": weekly_path,
        "scenario_simulation": sim_path,
    }
