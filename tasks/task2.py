from pathlib import Path
import json

TASK_NAME = "key_value_pairs"
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "task2_data.json"


def load_task():
    with DATA_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)
