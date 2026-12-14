"""Summarize finite public records. Gaps, unresolved windows and simulated fills are distinct."""

import json
import sys
from collections import Counter
from pathlib import Path

from almach_score import score
from paper_forward import BLOCKED, MAIN, PERIOD, SCENARIOS

START = 1797066900


def summarize(rows, now, start=START):
    end = start + PERIOD
    scheduled = {s for s in range(start, end, 300) if s // 3600 % 24 not in BLOCKED}
    keyed = {r["s"]: r for r in rows}
    if len(keyed) != len(rows) or not set(keyed) <= scheduled:
        raise ValueError("Unexpected or duplicate window")
    due = {s for s in scheduled if s + 277 <= now}
    observed = [r for r in rows if r["status"] in ("observed", "settled")]
    complete = [r for r in observed if r["status"] == "settled"]
    gaps = [r for r in rows if r["status"] == "gap"]
    if len(gaps) + len(observed) != len(rows) or any(
        sum(r["counts"].values()) != 258 for r in observed
    ):
        raise ValueError("Incomplete or unknown record")
    report = dict(
        start=start,
        end=end,
        checked=now,
        scheduled=len(scheduled),
        due=len(due),
        missing=len(due - set(keyed)),
        gaps=len(gaps),
        observed=len(observed),
        pending=len(observed) - len(complete),
        settled=len(complete),
        signals=sum(r["intent"] is not None for r in observed),
        reasons=sum((Counter(r["counts"]) for r in observed), Counter()),
        scenarios={},
    )
    for lag, persist in SCENARIOS:
        key = str(lag) + ("_persist" if persist else "")
        data = []
        daily = Counter()
        for r in complete:
            f = r["fills"][key] if r["intent"] else dict(qty=0, cost=0, net=0)
            q, c, n = f["qty"], f["cost"], f["net"]
            if not (0 <= c <= 1.05 and 0 <= q <= 1 / 0.53 + 1e-9):
                raise ValueError("Unexpected paper size")
            data.append([r["s"], key, lag, int(bool(r["intent"])), q, c, n, n])
            daily[r["s"] // 86400] += n - 0.01 * q
        result = score(data)
        result.pop("worst_cap")
        result["extra_no_best_day"] = (
            round(sum(daily.values()) - max(daily.values()), 6) if daily else None
        )
        report["scenarios"][key] = result
    main = report["scenarios"][MAIN]
    report["ready_for_review"] = bool(
        now >= end
        and len(complete) == len(scheduled)
        and main["n"] >= 100
        and main["extra_no_best_day"] > 0
        and main["lo"] > 0
    )
    return report


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[1]).read_text())
    print(json.dumps(summarize(data["rows"], data["now"]), indent=2))
