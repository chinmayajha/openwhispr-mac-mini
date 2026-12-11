"""Print formatted summary of finalist stress-test results (muffled, quiet, reverb, Hindi, custom dict)."""

from __future__ import annotations

import glob
import json
import statistics
import sys
from pathlib import Path


def main() -> None:
    stress_dir = Path(sys.argv[1])
    files = sorted(glob.glob(str(stress_dir / "*.json")))
    print("Model                                  |   muffled   |  quiet_fan  |   reverb    |    hindi    | custom_dict")
    print("-" * 112)
    for p in files:
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        name = f"{d['model']} (dict={int(d['use_dict'])})"
        rows = d["results"]
        by_cat = {}
        for cat in ("muffled", "quiet_fan", "reverb", "hindi", "custom_dict"):
            crows = [r for r in rows if r["category"] == cat]
            if crows:
                wer = round(100.0 * statistics.mean(r["norm_wer"] for r in crows), 1)
                kw_h = sum(r["keyword_hits"] for r in crows)
                kw_t = sum(r["keyword_total"] for r in crows)
                by_cat[cat] = f"{wer:5.1f}%({kw_h}/{kw_t})"
        print(
            f"{name:38s} | {by_cat.get('muffled', '-'):>11s} | {by_cat.get('quiet_fan', '-'):>11s} "
            f"| {by_cat.get('reverb', '-'):>11s} | {by_cat.get('hindi', '-'):>11s} | {by_cat.get('custom_dict', '-'):>11s}"
        )

    print("\n=== SAMPLE OUTPUTS (muffled_01, quiet_02, reverb_01, hindi_01, dict_01) ===")
    for p in files:
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        print(f"\n--- {d['model']} (dict={int(d['use_dict'])}) ---")
        for sid in ("muffled_01", "quiet_02", "reverb_01", "hindi_01", "dict_01"):
            r = next(x for x in d["results"] if x["id"] == sid)
            print(f"  [{sid:10s}] ({r['latency_ms']:6.1f}ms) {r['hypothesis']}")


if __name__ == "__main__":
    main()
