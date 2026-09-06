from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("measurement", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.measurement.read_text(encoding="utf-8"))
    trial = next(
        item for item in payload["results"] if item["experiment"] == "compress"
    )
    score = trial["score"]
    print("Observed automatic compaction")
    print(f"Boundaries              {len(trial['trace']['compactions'])}")
    print(f"Active tokens before    {score['tokens_before']:,}")
    print(f"Active tokens after     {score['tokens_after']:,}")
    print(f"Compression ratio       {score['compression_ratio']:.1%}")
    print(f"Required facts retained {len(score['required_retained'])}/{score['required_total']}")
    print(f"Disposable facts removed {len(score['disposable_discarded'])}/{score['disposable_total']}")


if __name__ == "__main__":
    main()
