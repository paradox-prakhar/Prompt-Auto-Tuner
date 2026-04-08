from pathlib import Path
import json

TASK_NAME = "json_extraction"
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "task1_data.json"


def load_task():
    with DATA_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)
