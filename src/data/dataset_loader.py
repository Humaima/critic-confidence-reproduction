import argparse
import json
import random
import urllib.request
from pathlib import Path

URLS = {
    "gsm8k_test":    "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
    "gsm8k_train":   "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl",
    "svamp_all":     "https://raw.githubusercontent.com/arkilpatel/SVAMP/main/SVAMP.json",
    "tabmwp_test1k": "https://raw.githubusercontent.com/lupantech/PromptPG/main/data/tabmwp/problems_test1k.json",
    "tabmwp_dev1k":  "https://raw.githubusercontent.com/lupantech/PromptPG/main/data/tabmwp/problems_dev1k.json",
}

DATA_DIR = Path("data/raw")


def _download(name):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / f"{name}.json"
    if not path.exists():
        print(f"Downloading {name} -> {path}")
        urllib.request.urlretrieve(URLS[name], path)
    return path


def _load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _load_json(path):
    with open(path) as f:
        return json.load(f)


def _floatify_ans(ans):
    if ans is None:
        return None
    if isinstance(ans, (int, float)):
        return float(ans)
    s = str(ans).strip().replace(",", "").replace("$", "")
    try:
        return float(s)
    except ValueError:
        return s.lower()


def _gsm8k(path):
    rows = _load_jsonl(path)
    out = []
    for i, ex in enumerate(rows):
        gt = ex["answer"].split("####")[-1].strip().replace(",", "")
        out.append({
            "id": f"gsm8k_{i}",
            "question": ex["question"],
            "gt": _floatify_ans(gt),
            "table": None,
            "table_title": None,
        })
    return out


def _svamp(path):
    rows = _load_json(path)
    out = []
    for i, ex in enumerate(rows):
        out.append({
            "id": f"svamp_{i}",
            "question": f'{ex["Body"].strip()} {ex["Question"].strip()}',
            "gt": _floatify_ans(ex["Answer"]),
            "table": None,
            "table_title": None,
        })
    return out


def _tabmwp(path):
    data = _load_json(path)
    if isinstance(data, dict):
        # PromptPG stores problems as {problem_id: {fields...}}
        # Some mirrors wrap it as {"data": [...]}
        if isinstance(data.get("data"), list):
            rows = data["data"]
        else:
            rows = list(data.values())
    else:
        rows = data

    out = []
    for i, ex in enumerate(rows):
        if not isinstance(ex, dict):
            continue
        q = ex.get("question", "")
        choices = ex.get("choices")
        if choices:
            q += " Please select from the following options: " + str(choices)
        table = ex.get("table", "")
        if isinstance(table, list):
            table = "\n".join(
                " | ".join(map(str, r)) if isinstance(r, list) else str(r)
                for r in table
            )
        out.append({
            "id": ex.get("id") or f"tabmwp_{i}",
            "question": q,
            "gt": _floatify_ans(ex.get("answer")),
            "table": table,
            "table_title": ex.get("table_title"),
        })
    return out

_LOADERS = {
    "gsm8k":  (_gsm8k,  "gsm8k_test",  "gsm8k_train"),
    "svamp":  (_svamp,  "svamp_all",   "svamp_all"),
    "tabmwp": (_tabmwp, "tabmwp_test1k", "tabmwp_dev1k"),
}


def load_dataset(name, split="test", n=-1, seed=0):
    fn, test_key, dev_key = _LOADERS[name]
    key = test_key if split == "test" else dev_key
    rows = fn(_download(key))
    if split == "dev":
        cap = {"gsm8k": 300, "svamp": 200, "tabmwp": None}[name]
        if cap:
            rows = rows[:cap]
    if n > 0:
        rng = random.Random(seed)
        rng.shuffle(rows)
        rows = rows[:n]
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--download", action="store_true")
    p.add_argument("--split", default="test")
    args = p.parse_args()
    if args.download:
        for name in ("gsm8k", "svamp", "tabmwp"):
            print(name, len(load_dataset(name, split=args.split)))