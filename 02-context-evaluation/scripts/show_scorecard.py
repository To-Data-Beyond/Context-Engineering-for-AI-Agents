from __future__ import annotations

import argparse
import json
from pathlib import Path


def percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("measurement", type=Path)
    args = parser.parse_args()
    summary = json.loads(args.measurement.read_text(encoding="utf-8"))["summary"]
    print("Context evaluation scorecard")
    print(f"Write precision           {percent(summary['write']['precision'])}")
    print(f"Write recall              {percent(summary['write']['recall'])}")
    print(
        "Memory select P / R      "
        f"{percent(summary['select']['memory_retrieval_precision'])} / "
        f"{percent(summary['select']['memory_retrieval_recall'])}"
    )
    print(
        "Knowledge select P / R   "
        f"{percent(summary['select']['knowledge_retrieval_precision'])} / "
        f"{percent(summary['select']['knowledge_retrieval_recall'])}"
    )
    print(f"Compression retention     {percent(summary['compress']['retention_rate'])}")
    print(f"Compression discard       {percent(summary['compress']['discard_rate'])}")
    print(f"Context failure pass rate {percent(summary['stress']['pass_rate'])}")
    print(f"Included SDK estimate     ${summary['estimated_spend_usd']:.3f}")


if __name__ == "__main__":
    main()
