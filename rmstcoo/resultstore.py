# code/resultstore.py
import json
import os

PATH = os.path.join(os.path.dirname(__file__), "..", "results", "values.json")


def _load():
    if not os.path.exists(PATH):
        return {}
    with open(PATH) as f:
        return json.load(f)


def _save(d):
    os.makedirs(os.path.dirname(PATH), exist_ok=True)
    with open(PATH, "w") as f:
        json.dump(d, f, indent=2, sort_keys=True)


def put(dotted_key, value):
    d = _load()
    node = d
    parts = dotted_key.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value
    _save(d)


def get(dotted_key):
    d = _load()
    node = d
    for p in dotted_key.split("."):
        node = node[p]   # raises KeyError if missing
    return node
