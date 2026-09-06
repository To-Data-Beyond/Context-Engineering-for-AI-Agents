import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research_agent.workspace import safe_artifact_path


def main() -> None:
    workspace = Path("workspace")
    try:
        safe_artifact_path(workspace, "../outside.txt")
    except ValueError as error:
        print(f"Blocked artifact path: {error}")


if __name__ == "__main__":
    main()
