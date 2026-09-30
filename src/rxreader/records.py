import json
from pathlib import Path


def last_records(path: Path) -> dict[str, dict]:
    """The last record per page_id (a retried page supersedes its error); unparseable lines are skipped."""
    recs: dict[str, dict] = {}
    for text in path.read_text().splitlines():
        try:
            rec = json.loads(text)
            recs[rec["page_id"]] = rec
        except (ValueError, KeyError, TypeError):
            continue
    return recs
