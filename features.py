from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Dict, List, Optional

from .utils import derive_created_closed, parse_dt, safe_sorted_events, is_comment_event, masked_author

@dataclass
class FeatureRow:
    repo: str
    issue_id: int
    # common early-window features
    time_to_first_response_hours: Optional[float]
    num_events_window: int
    num_comments_window: int
    num_unique_users_window: int
    initial_text_length: int
    time_since_last_comment_hours: Optional[float]

    # labels (may be None if not derivable)
    resolution_hours: Optional[float]
    y_escalation: Optional[int]
    y_long_resolution: Optional[int]
    y_reopen: Optional[int]

def extract_features_and_labels(
    row: Dict[str, Any],
    window_hours: int = 48,
    long_resolution_percentile_threshold_hours: Optional[float] = None,
) -> Optional[FeatureRow]:
    """
    Extract features in the first `window_hours` after creation and derive labels.

    NOTE: Your notebook contains '...' placeholders in the feature functions.
    This implementation follows the *intended* logic based on the surrounding cells:
    - time_to_first_response: first event authored by someone other than the opener
    - escalation: >= 3 unique users overall
    - reopen: >= 2 close events
    - long_resolution: resolution_hours > provided percentile threshold (computed on training set)
    """
    events = row.get("events")
    if not isinstance(events, list) or not events:
        return None

    created_at, closed_at = derive_created_closed(events)
    if created_at is None:
        return None

    events_sorted = safe_sorted_events(events)
    if not events_sorted:
        return None

    early_cutoff = created_at + timedelta(hours=window_hours)
    early_events = [e for e in events_sorted if parse_dt(e["datetime"]) <= early_cutoff]

    opener = masked_author(events_sorted[0])

    # time to first response (hours) — first authored event by a different user
    t_first = None
    if opener:
        for e in early_events[1:]:
            a = masked_author(e)
            if a and a != opener:
                t_first = (parse_dt(e["datetime"]) - created_at).total_seconds() / 3600.0
                break

    # counts inside window
    num_events = len(early_events)
    num_comments = sum(1 for e in early_events if is_comment_event(e))
    users_window = {masked_author(e) for e in early_events if masked_author(e)}
    num_unique_users = len(users_window)

    # time since last comment up to cutoff
    last_comment_dt = None
    for e in reversed(early_events):
        if is_comment_event(e):
            last_comment_dt = parse_dt(e["datetime"])
            break
    time_since_last_comment = None
    if last_comment_dt is not None:
        time_since_last_comment = (early_cutoff - last_comment_dt).total_seconds() / 3600.0

    initial_text_length = len((events_sorted[0].get("text") or ""))

    # labels
    users_all = {masked_author(e) for e in events_sorted if masked_author(e)}
    y_escalation = int(len(users_all) >= 3) if users_all else 0

    resolution_hours = None
    if created_at and closed_at:
        resolution_hours = (closed_at - created_at).total_seconds() / 3600.0

    close_events = [e for e in events_sorted if "close" in (e.get("action") or "").lower()]
    y_reopen = int(len(close_events) >= 2)

    y_long = None
    if resolution_hours is not None and long_resolution_percentile_threshold_hours is not None:
        y_long = int(resolution_hours > long_resolution_percentile_threshold_hours)

    return FeatureRow(
        repo=str(row.get("repo", "")),
        issue_id=int(row.get("issue_id", -1)),
        time_to_first_response_hours=t_first,
        num_events_window=num_events,
        num_comments_window=num_comments,
        num_unique_users_window=num_unique_users,
        initial_text_length=initial_text_length,
        time_since_last_comment_hours=time_since_last_comment,
        resolution_hours=resolution_hours,
        y_escalation=y_escalation,
        y_long_resolution=y_long,
        y_reopen=y_reopen,
    )
