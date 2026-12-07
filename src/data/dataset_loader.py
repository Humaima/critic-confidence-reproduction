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
        tmp = path.with_suffix(".part")          # a failed download never leaves a bad cached file
        urllib.request.urlretrieve(URLS[name], tmp)
        tmp.replace(path)
    return path


# encoding="utf-8": the Windows default codepage turns "°C" into "Â°C" in TabMWP tables
def _load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _load_json(path):
    with open(path, encoding="utf-8") as f:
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
    # PromptPG stores problems as {problem_id: {fields...}}; some mirrors use {"data": [...]} or a list
    if isinstance(data, dict) and not isinstance(data.get("data"), list):
        rows = list(data.items())
    else:
        rows = list(enumerate(data["data"] if isinstance(data, dict) else data))

    out = []
    for pid, ex in rows:
        if not isinstance(ex, dict):
            continue
        q = ex.get("question", "")
        choices = ex.get("choices")
        if choices:
            q += " Choose from the the options: " + str(choices)      # same wording as prompts/tabmwp/*.md
        table = ex.get("table", "")
        if isinstance(table, list):
            table = "\n".join(
                " | ".join(map(str, r)) if isinstance(r, list) else str(r)
                for r in table
            )
        out.append({
            "id": f"tabmwp_{ex.get('id') or pid}",   # PromptPG problem id, traceable to the source file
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


# The 200-question test pilot used for every reported result: load_dataset(name, "test", n=200, seed=0)
PILOT_N, PILOT_SEED = 200, 0


def load_dataset(name, split="test", n=-1, seed=0):
    fn, test_key, dev_key = _LOADERS[name]
    key = test_key if split == "test" else dev_key
    rows = fn(_download(key))
    if split == "dev":
        if name == "svamp":
            # SVAMP has only one file, so dev and test come from the same 1,000 questions.
            # Dev = the first 200 questions (in file order) that are NOT in the test pilot,
            # so Phase 5 thresholds are never tuned on test questions. (The old dev set, the
            # first 200 rows, shared 37 questions with the pilot.)
            pilot = {r["id"] for r in load_dataset("svamp", "test", n=PILOT_N, seed=PILOT_SEED)}
            rows = [r for r in rows if r["id"] not in pilot][:200]
        else:
            cap = {"gsm8k": 300, "tabmwp": None}[name]   # gsm8k: train set; tabmwp: its own dev1k file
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