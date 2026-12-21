"""Does structured output actually help? Extract people's details from short descriptions,
with and without the JSON constraint, and score the answers against the truth.

  python bench_structured.py --model weights/smollm2 --n 30
  python bench_structured.py --model weights/smollm2 --n 30 --device cuda --dtype float16

Both modes get the identical prompt (the schema is described in the system message); the only
difference is whether invalid tokens are masked. Reports, per mode: how often the reply is
valid JSON, how often it matches the schema, field-by-field accuracy, and speed.
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch

from servellm.generation import stream
from servellm.loader import load_model
from servellm.structured import make_constraint, validate
from servellm.tokenizer import Tokenizer

SCHEMA = json.loads(Path(__file__).with_name("examples").joinpath("person.json").read_text())
FIRST = ["Priya", "Arjun", "Meera", "Rahul", "Ananya", "Vikram", "Sara", "Kabir", "Nisha", "Rohan", "Fatima", "Dev"]
LAST = ["Sharma", "Iyer", "Khan", "Patel", "Reddy", "Das", "Singh", "Menon", "Gupta", "Joshi"]
CITIES = ["Pune", "Chennai", "Delhi", "Bengaluru", "Kolkata", "Jaipur", "Hyderabad", "Mumbai", "Lucknow", "Kochi"]
JOBS = ["data analyst", "teacher", "nurse", "software engineer", "chef", "architect", "journalist", "pilot"]
SKILLS = ["python", "sql", "cooking", "public speaking", "excel", "photography", "react", "statistics", "first aid", "design"]
TEMPLATES = [
    "{name} is a {age}-year-old {job} who lives in {city}. {pron} is good at {skills}.",
    "Meet {name} from {city}: {age} years old, works as a {job}, skilled in {skills}.",
    "{city}-based {job} {name} ({age}) lists {skills} as {poss} main skills.",
    "At {age}, {name} already works as a {job} in {city}, and knows {skills}.",
]


def dataset(n, seed=0):
    rng = random.Random(seed)
    items = []
    for _ in range(n):
        skills = rng.sample(SKILLS, rng.randint(1, 3))
        truth = {"name": f"{rng.choice(FIRST)} {rng.choice(LAST)}", "age": rng.randint(19, 64), "city": rng.choice(CITIES),
                 "job": rng.choice(JOBS), "skills": skills}
        she = rng.random() < 0.5
        fields = {**truth, "skills": " and ".join(skills)}   # the list in `truth`, written out as text
        text = rng.choice(TEMPLATES).format(**fields, pron="She" if she else "He", poss="her" if she else "his")
        items.append((text, truth))
    return items


def score(reply, truth):
    out = {"json": False, "schema": False, "name": False, "age": False, "city": False, "job": False, "skills": 0.0}
    try:
        value = json.loads(reply)
    except json.JSONDecodeError:
        return out
    out["json"] = True
    out["schema"] = validate(value, SCHEMA)
    if not isinstance(value, dict):
        return out
    norm = lambda x: str(x).strip().lower()
    out["name"] = norm(value.get("name")) == norm(truth["name"])
    out["age"] = value.get("age") == truth["age"]
    out["city"] = norm(value.get("city")) == norm(truth["city"])
    out["job"] = norm(truth["job"]) in norm(value.get("job"))
    got = {norm(s) for s in value.get("skills", [])} if isinstance(value.get("skills"), list) else set()
    want = {norm(s) for s in truth["skills"]}
    out["skills"] = len(got & want) / len(got | want) if got | want else 1.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="weights/smollm2")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--tokens", type=int, default=120)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--out", default="benchmarks/structured.md")
    a = ap.parse_args()

    tok = Tokenizer(a.model)
    model = load_model(a.model, dtype=a.dtype, device=a.device)
    system = "Extract the person's details from the user's text. Reply with JSON only, matching this JSON schema: " + json.dumps(SCHEMA)
    rows = {"unconstrained": [], "constrained": []}
    speed = {"unconstrained": [0, 0.0], "constrained": [0, 0.0]}
    examples = []
    for k, (text, truth) in enumerate(dataset(a.n)):
        prompt = tok.format_chat([{"role": "system", "content": system}, {"role": "user", "content": text}])
        ids = torch.tensor([tok.encode(prompt)])
        for mode in rows:
            constraint = make_constraint(SCHEMA, tok) if mode == "constrained" else None
            t0 = time.perf_counter()
            out = [int(t) for t in stream(model, ids, a.tokens, eos_id=tok.eos_id, constraint=constraint)]
            speed[mode][0] += len(out)
            speed[mode][1] += time.perf_counter() - t0
            reply = tok.decode(out).strip()
            rows[mode].append(score(reply, truth))
            if k < 3:
                examples.append((mode, text, reply))
        print(f"{k + 1}/{a.n}", end="\r", flush=True)

    lines = [f"# Structured output: {Path(a.model).name}, {a.n} extraction prompts, greedy, {a.device}/{a.dtype}", "",
             "| | Valid JSON | Matches schema | Name | Age | City | Job | Skills (overlap) | Tokens/s |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for mode, rs in rows.items():
        pct = lambda key: f"{100 * sum(r[key] for r in rs) / len(rs):.0f}%"
        tps = speed[mode][0] / max(speed[mode][1], 1e-9)
        lines.append(f"| {mode} | {pct('json')} | {pct('schema')} | {pct('name')} | {pct('age')} | {pct('city')} | "
                     f"{pct('job')} | {100 * sum(r['skills'] for r in rs) / len(rs):.0f}% | {tps:.1f} |")
    lines += ["", "Examples:", ""]
    for mode, text, reply in examples:
        lines += [f"- *{mode}* - {text}", f"  `{reply[:200]}`"]
    report = "\n".join(lines) + "\n"
    print(report)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
