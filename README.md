# Support Intelligence Agent  
Risk-Aware Ticket Prioritization with Machine Learning + Power BI

---

## Overview

Most support analytics focus on reporting outcomes — ticket volume, SLA compliance, backlog size.  
They explain *what happened*, but rarely answer:

**Which tickets actually matter — and why — before problems escalate?**

This project implements a **Support Intelligence Agent** that shifts analysis from averages to **risk-driven decision support**.  
Instead of optimizing for speed alone, it identifies behavioral patterns that quietly compound into reopenings, escalations, SLA strain, and customer trust erosion at scale.

The system combines:
- Machine-learning risk scoring
- Scenario-based loss estimation
- Analyst-centric decision framing
- BI-ready outputs for executive and operational review

---

## What This System Does

At a high level, the pipeline:

1. Ingests historical support ticket data (streaming or batch)
2. Extracts behavioral features tied to operational risk
3. Trains models for three risk dimensions:
   - Escalation risk
   - Long-resolution risk
   - Reopen risk
4. Scores incoming tickets on a weekly cadence
5. Aggregates results into decision-ready tables
6. Feeds Power BI dashboards for review and prioritization

The output is **not just a score** — it is a structured view of expected loss, tail risk, and analyst-actionable prioritization.

---

## Why This Matters

A key insight from this work:

**The highest operational exposure does not come from the worst tickets — it comes from acceptable-looking ones at scale.**

Individually, medium-risk tickets appear harmless.  
Collectively, they drive most reopenings, delays, and downstream support cost.

This system is designed to surface that hidden concentration of risk.

---

## Decision Framework

- Composite Risk Score ∈ [0, 1]
- Analyst review triggered for the top ~5–10% of weekly risk
- Scores inform prioritization, not automation
- Final decisions remain human-in-the-loop

This reflects real support operations where trust, context, and judgment matter.

---

## Repository Structure

.
├── run_pipeline.py # End-to-end batch pipeline (train → score → aggregate)
├── requirements.txt # Minimal, reproducible dependencies
├── pipeline/
│ ├── ingestion.py # Streaming / batch data access
│ ├── features.py # Feature extraction + label logic
│ ├── modeling.py # Model training and scoring
│ └── outputs.py # Aggregation + BI-ready tables
└── outputs/ # Generated CSVs 


---

## Quickstart

```bash
pip install -r requirements.txt
python run_pipeline.py \
  --n_train 2000 \
  --n_score 1000 \
  --week 2026-W01 \
  --out outputs
