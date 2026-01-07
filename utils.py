from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple

def parse_dt(x: str) -> datetime:
    """
    Parse ISO8601 datetimes from the dataset (often ends with 'Z').
    """
    return datetime.fromisoformat(x.replace("Z", "+00:00"))

def derive_created_closed(events: List[Dict[str, Any]]) -> Tuple[Optional[datetime], Optional[datetime]]:
    dts = [parse_dt(e["datetime"]) for e in events if e.get("datetime")]
    created_at = min(dts) if dts else None

    closed_dts: List[datetime] = []
    for e in events:
        if "close" in (e.get("action") or "").lower():
            if e.get("datetime"):
                closed_dts.append(parse_dt(e["datetime"]))
    closed_at = max(closed_dts) if closed_dts else None
    return created_at, closed_at

def safe_sorted_events(events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted([e for e in events if e.get("datetime")], key=lambda e: parse_dt(e["datetime"]))

def is_comment_event(e: Dict[str, Any]) -> bool:
    """
    Heuristic: in The Stack GitHub Issues dataset, comment-like events typically have non-empty text.
    """
    txt = (e.get("text") or "").strip()
    act = (e.get("action") or "").lower()
    if txt:
        return True
    if "comment" in act:
        return True
    return False

def masked_author(e: Dict[str, Any]) -> Optional[str]:
    a = e.get("masked_author")
    return a if isinstance(a, str) and a else None
