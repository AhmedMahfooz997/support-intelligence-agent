from __future__ import annotations

from typing import Any, Dict, Iterable, Iterator, Optional

def load_streaming_hf_dataset(ds_id: str = "bigcode/the-stack-github-issues", split: str = "train", config: str = "default") -> Iterable[Dict[str, Any]]:
    """
    Streaming loader (HuggingFace datasets). Matches your notebook's approach.
    """
    from datasets import load_dataset
    ds = load_dataset(ds_id, config, split=split, streaming=True)
    return ds

def take_n(ds: Iterable[Dict[str, Any]], n: int) -> list[Dict[str, Any]]:
    from itertools import islice
    return list(islice(ds, n))
