from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research_agent.workspace import initialize_workspace


def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        workspace = initialize_workspace(root, "Which memory architecture fits?")
        print("workspace/")
        for path in sorted(workspace.rglob("*")):
            suffix = "/" if path.is_dir() else ""
            print(f"  {path.relative_to(workspace)}{suffix}")


if __name__ == "__main__":
    main()
