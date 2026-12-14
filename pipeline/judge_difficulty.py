# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "transformers>=4.45", "accelerate", "pandas"]
# ///
"""
judge_difficulty.py — open judge models rate every lecture minute on four difficulty dimensions.

Phase 2, candidate target A2 (free alternative to an API judge). Two independent judges:

  geval       Qwen2.5-7B-Instruct, G-Eval style (Liu et al., 2023): rubric + evaluation steps,
              then the score is the probability-weighted mean over the tokens "1".."5" at the
              answer position (one forward pass, no sampling)
  prometheus  Prometheus 2 7B (Kim et al., 2024), a model trained for rubric-based grading:
              writes short feedback, then "[RESULT] k"

Dimensions (1-5 each): novelty, abstraction, prerequisites, density — see RUBRICS.
Each minute is judged with the previous minute as context.

Input:  transcript_minutes.jsonl (scripts/make_transcript_minutes.py; private Kaggle dataset)
Output: judge_scores.csv  (lecture_id, minute, judge, dimension, score) + judge_timing.json

Usage:
    python pipeline/judge_difficulty.py --pilot 10        # 10 diverse lectures (default on Kaggle)
    python pipeline/judge_difficulty.py --all --judges geval
"""
import argparse
import json
import re
import time
from pathlib import Path

ON_KAGGLE = Path("/kaggle/input").exists()
ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
OUT = Path("/kaggle/working/results") if ON_KAGGLE else ROOT / "results"
PILOT_DEFAULT = 10  # Kaggle runs take no arguments
JUDGES_DEFAULT = ["geval", "prometheus"]

RUBRICS = {
    "novelty": ("How much new material does this minute introduce?",
                ["Nothing new: recap, logistics, chat, or repetition of what was already said.",
                 "Mostly familiar ideas, with a small new detail or example.",
                 "One new concept, term or result, introduced with explanation.",
                 "Several new concepts, terms or symbols in one minute.",
                 "A dense stream of new concepts, definitions or notation."]),
    "abstraction": ("How abstract is the reasoning in this minute?",
                    ["Concrete and narrative: stories, everyday examples, descriptions.",
                     "Mostly concrete, with a simple general statement.",
                     "Mix of concrete examples and general principles.",
                     "Mostly abstract: general rules, formal relationships, symbolic reasoning.",
                     "Highly abstract: formal derivation, proof, or manipulation of abstract objects."]),
    "prerequisites": ("How much prior knowledge does a listener need to follow this minute?",
                      ["None: anyone could follow it.",
                       "Everyday or high-school knowledge.",
                       "Some subject background or earlier parts of the lecture.",
                       "Solid subject background and careful attention to earlier material.",
                       "Advanced background; hard to follow without specialist knowledge."]),
    "density": ("How much happens per unit of time in this minute?",
                ["Very little: slow pace, pauses, repetition, filler.",
                 "Relaxed pace with some repetition.",
                 "Steady pace, ideas explained once with an example.",
                 "Fast: several steps or points with little repetition.",
                 "Very fast: many steps, little explanation or recap."]),
}


def load_lectures(n_pilot):
    path = next(Path("/kaggle/input").rglob("transcript_minutes.jsonl")) if ON_KAGGLE \
        else ROOT / "data" / "kaggle" / "source" / "transcript_minutes.jsonl"
    lec = [json.loads(l) for l in path.open(encoding="utf-8")]
    if not n_pilot:
        return lec
    # pilot: one lecture per channel, long-form channels first, at least 8 minutes long
    by_ch = {}
    for l in sorted(lec, key=lambda l: (l["band"] != "HIGH", l["lecture_id"])):
        if len(l["minutes"]) >= 8 and l["channel"] not in by_ch:
            by_ch[l["channel"]] = l
    return list(by_ch.values())[:n_pilot]


def items(lectures):
    for l in lectures:
        for m, text in enumerate(l["minutes"]):
            prev = l["minutes"][m - 1][-600:] if m else ""
            yield l["lecture_id"], m, l["title"], prev, text or "(no speech)"


def geval_prompt(dim, title, prev, text):
    q, anchors = RUBRICS[dim]
    scale = "\n".join(f"{i + 1}: {a}" for i, a in enumerate(anchors))
    return (f"You evaluate one minute of a lecture transcript (automatic speech recognition, small errors "
            f"are normal) for a motivated first-year university student.\n\nCriterion: {q}\n{scale}\n\n"
            f"Evaluation steps:\n1. Read the context and the minute.\n2. Judge the minute only on the criterion.\n"
            f"3. Answer with a single digit from 1 to 5.\n\nLecture: {title}\n"
            f"Previous minute (context, do not rate): ...{prev}\n\nMinute to rate:\n{text}\n\nScore (1-5):")


PROM_SYSTEM = ("You are a fair judge assistant tasked with providing clear, objective feedback based on specific "
               "criteria, ensuring each assessment reflects the absolute standards set for performance.")


def prometheus_prompt(dim, title, prev, text):
    q, anchors = RUBRICS[dim]
    rubric = f"[{q}]\n" + "\n".join(f"Score {i + 1}: {a}" for i, a in enumerate(anchors))
    return ("###Task Description:\nAn instruction (might include an Input inside it), a response to evaluate, and a "
            "score rubric representing a evaluation criteria are given.\n1. Write a detailed feedback that assess the "
            "quality of the response strictly based on the given score rubric, not evaluating in general.\n2. After "
            "writing a feedback, write a score that is an integer between 1 and 5. You should refer to the score rubric.\n"
            "3. The output format should look as follows: \"(write a feedback for criteria) [RESULT] (an integer number "
            "between 1 and 5)\"\n4. Please do not generate any other opening, closing, and explanations.\n\n"
            f"###The instruction to evaluate:\nTeach the next minute of the lecture \"{title}\". "
            f"The previous minute was: ...{prev}\n\n###Response to evaluate:\n{text}\n\n"
            f"###Score Rubrics:\n{rubric}\n\n###Feedback: ")


def run_geval(rows, batch=16):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name = "Qwen/Qwen2.5-7B-Instruct"
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16, device_map="auto").eval()
    digit_ids = [tok.encode(str(k), add_special_tokens=False)[0] for k in range(1, 6)]
    out, jobs = [], [(r, d) for r in rows for d in RUBRICS]
    for i in range(0, len(jobs), batch):
        chunk = jobs[i:i + batch]
        texts = [tok.apply_chat_template([{"role": "user", "content": geval_prompt(d, *r[2:])}],
                                         tokenize=False, add_generation_prompt=True) for r, d in chunk]
        enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            logits = model(**enc).logits[:, -1, :].float()
        p = torch.softmax(logits[:, digit_ids], dim=-1).cpu()
        for (r, d), probs in zip(chunk, p):
            out.append({"lecture_id": r[0], "minute": r[1], "judge": "geval", "dimension": d,
                        "score": float((probs * torch.arange(1, 6)).sum())})
        if (i // batch) % 250 == 249:  # checkpoint: a timeout or crash keeps what is done
            import pandas as pd
            pd.DataFrame(out).to_csv(OUT / "judge_scores_geval.partial.csv", index=False)
            print(f"  {len(out):,} / {len(jobs):,} judgements", flush=True)
    del model; torch.cuda.empty_cache()
    return out


def run_prometheus(rows, batch=4):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name = "prometheus-eval/prometheus-7b-v2.0"
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    tok.pad_token = tok.pad_token or tok.eos_token
    # balanced over both T4s: leaves room on GPU 0 for generation (pilot OOM'd with "auto")
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16, device_map="balanced").eval()
    out, jobs = [], [(r, d) for r in rows for d in RUBRICS]
    for i in range(0, len(jobs), batch):
        chunk = jobs[i:i + batch]
        texts = [f"[INST] {PROM_SYSTEM}\n\n{prometheus_prompt(d, *r[2:])} [/INST]" for r, d in chunk]
        enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=220, do_sample=False, pad_token_id=tok.pad_token_id)
        for (r, d), g in zip(chunk, gen[:, enc.input_ids.shape[1]:]):
            m = re.search(r"\[RESULT\]\s*([1-5])", tok.decode(g, skip_special_tokens=True))
            out.append({"lecture_id": r[0], "minute": r[1], "judge": "prometheus", "dimension": d,
                        "score": float(m.group(1)) if m else None})
    del model; torch.cuda.empty_cache()
    return out


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", type=int, default=PILOT_DEFAULT)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--judges", nargs="+", default=JUDGES_DEFAULT)
    args, _ = ap.parse_known_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if len(args.judges) > 1:  # one fresh process per judge: no GPU memory carried between models
        import subprocess, sys
        for j in args.judges:
            cmd = [sys.executable, __file__, "--judges", j] + (["--all"] if args.all else ["--pilot", str(args.pilot)])
            subprocess.run(cmd, check=True)
        return
    j = args.judges[0]
    lectures = load_lectures(None if args.all else args.pilot)
    rows = list(items(lectures))
    print(f"{len(lectures)} lectures, {len(rows)} minutes, judge {j}", flush=True)
    t0 = time.time()
    scores = run_geval(rows) if j == "geval" else run_prometheus(rows)
    secs = round(time.time() - t0)
    print(f"{j}: {secs} s for {len(rows) * len(RUBRICS)} judgements", flush=True)
    df = pd.DataFrame(scores)
    df.to_csv(OUT / f"judge_scores_{j}.csv", index=False)
    (OUT / f"judge_timing_{j}.json").write_text(json.dumps(
        {"lectures": [l["lecture_id"] for l in lectures], "minutes": len(rows), "seconds": secs}, indent=1))
    print(df.groupby("dimension").score.describe()[["count", "mean", "std"]].round(2))


def require_internet(host="huggingface.co"):
    """Fail in seconds, not after minutes of download retries, when the run has no internet."""
    import socket
    try:
        socket.create_connection((host, 443), timeout=5).close()
    except OSError as e:
        raise SystemExit(f"No internet ({e}). The judge models download from {host}: "
                         "in the Kaggle editor turn Settings -> Internet on, then Save & Run All.")


if __name__ == "__main__":
    require_internet()
    main()
