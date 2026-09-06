from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("measurement", type=Path)
    args = parser.parse_args()
    ablations = json.loads(args.measurement.read_text(encoding="utf-8"))[
        "summary"
    ]["ablations"]
    print("Configuration        Success  Precision  Exposed  Context")
    for name, score in ablations.items():
        print(
            f"{name:20}"
            f"{score['task_success_rate']:>7.0%}"
            f"{score['context_precision']:>11.0%}"
            f"{score['exposure_ratio']:>9.0%}"
            f"{score['mean_final_context_tokens']:>9,.0f}"
        )


if __name__ == "__main__":
    main()
