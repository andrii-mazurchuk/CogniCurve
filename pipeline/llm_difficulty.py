# /// script
# requires-python = ">=3.10"
# dependencies = ["anthropic>=0.100", "huggingface_hub>=0.23", "pandas"]
# ///
"""
llm_difficulty.py — a language model rates the conceptual difficulty of every lecture minute.

Phase 2 candidate target (Checkpoint A). GPT-2 surprisal measures how unpredictable the words
are; this asks a strong model how hard the *ideas* are, minute by minute, with a fixed rubric.

    transcript (Whisper word TSVs, private HF PUM-clips) -> 60-second windows from second 3
    -> one Message Batches request per 5 consecutive minutes (cached rubric as system prompt)
    -> JSON {"minutes": [{"minute": m, "difficulty": 1-10}, ...]} (structured outputs)
    -> data/source/llm_difficulty.csv  (lecture_id, minute, difficulty, model)

Steps (the batch runs asynchronously at 50% of the normal price, usually within an hour):
    uv run pipeline/llm_difficulty.py estimate             # token + cost estimate, no API calls
    uv run pipeline/llm_difficulty.py submit               # creates the batch, saves its id
    uv run pipeline/llm_difficulty.py collect              # waits for it, writes the CSV
Options: --model (default claude-opus-5-5), --lectures N (first N, for a trial run)

Credentials: ANTHROPIC_API_KEY (or any credential the Anthropic SDK resolves); HF login for the TSVs.
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TSV_DIR = ROOT / "data" / "tsv"
STATE = ROOT / "data" / "llm_batch.json"
OUT = ROOT / "data" / "source" / "llm_difficulty.csv"
SRC_REPO = "AndriiMazurchuk/PUM-clips"
GROUP, TRIM_START = 5, 3  # minutes per request; TRIBE warm-up seconds (rows start at second 3)
PRICE = {  # $ per 1M tokens, standard (batch = half); from the claude-api skill model table, 2026-11
    "claude-opus-5-5": (4.00, 20.00), "claude-sonnet-5-5": (2.00, 10.00), "claude-haiku-5-5": (0.10, 0.50)}

RUBRIC = """You rate how conceptually demanding each minute of a university-style lecture is for a \
typical motivated undergraduate watching it for the first time. You see the lecture title and the \
transcript of several consecutive minutes (automatic speech recognition, so expect small errors).

Rate every minute from 1 to 10:
1-2  recap, logistics, jokes, anecdotes, or plain narrative with familiar ideas
3-4  explaining concrete, familiar ideas; few new terms; slow pace
5-6  introducing a new concept or term with explanation, or a moderately technical step
7-8  dense new material: several new concepts or terms, abstract reasoning, derivations, \
formal notation spoken aloud, or steps that rely on earlier material
9-10 very dense: rapid formal derivation or proof, multiple interacting abstractions, \
heavy prerequisites, little explanation

Judge the ideas, not the vocabulary: a minute of simple words about a hard idea is hard; a minute \
of jargon used casually in a story is not. Rate each minute on its own content, but use the \
neighbouring minutes for context. A minute with no or almost no speech gets 1."""

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["minutes"],
          "properties": {"minutes": {"type": "array", "items": {
              "type": "object", "additionalProperties": False, "required": ["minute", "difficulty"],
              "properties": {"minute": {"type": "integer"}, "difficulty": {"type": "integer"}}}}}}


def windows(limit=None):
    """Yield (lecture_id, title, [(minute, text), ...]) per lecture from the word-level TSVs."""
    from huggingface_hub import hf_hub_download
    man = pd.read_csv(ROOT / "data" / "source" / "enriched_manifest.csv").drop_duplicates("lecture_id")
    man = man.sort_values("lecture_id").head(limit or len(man))
    TSV_DIR.mkdir(parents=True, exist_ok=True)
    for row in man.itertuples():
        path = TSV_DIR / f"{row.lecture_id}.tsv"
        if not path.exists():
            try:
                hf_hub_download(SRC_REPO, f"{row.lecture_id}.tsv", repo_type="dataset", local_dir=TSV_DIR)
            except Exception:
                continue
        t = pd.read_csv(path, sep="\t", keep_default_na=False)  # words like "None" stay text
        if t.empty:
            continue
        t["minute"] = ((t.start.astype(float) - TRIM_START) // 60).clip(lower=0).astype(int)
        n_min = int(max(row.duration_s - TRIM_START, 1) // 60) + 1
        words = t.groupby("minute").text.apply(lambda w: " ".join(map(str, w)))
        yield row.lecture_id, row.title, [(m, words.get(m, "")) for m in range(n_min)]


def requests(model, limit=None):
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    system = [{"type": "text", "text": RUBRIC, "cache_control": {"type": "ephemeral"}}]
    for lid, title, mins in windows(limit):
        for g in range(0, len(mins), GROUP):
            chunk = mins[g:g + GROUP]
            body = "\n\n".join(f"[minute {m}]\n{txt or '(no speech)'}" for m, txt in chunk)
            prompt = (f"Lecture: {title}\n\nRate minutes {chunk[0][0]}-{chunk[-1][0]}.\n\n{body}")
            yield Request(custom_id=f"{lid}|{g}", params=MessageCreateParamsNonStreaming(
                model=model, max_tokens=4096, system=system,
                output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
                messages=[{"role": "user", "content": prompt}]))


def estimate(args):
    n_req, words = 0, 0
    for lid, title, mins in windows(args.lectures):
        n_req += -(-len(mins) // GROUP)
        words += sum(len(t.split()) for _, t in mins)
    inp = words * 1.35 + n_req * (60 + 40)  # transcript tokens + per-request title/framing
    rubric = n_req * 300                    # cached after the first request: billed at ~10%
    out = n_req * 400                       # JSON (~60) + low-effort thinking (rough)
    pi, po = PRICE.get(args.model, PRICE["claude-opus-5-5"])
    cost = (inp * pi + rubric * pi * 0.1 + out * po) / 1e6 * 0.5
    print(f"{n_req:,} requests · ~{words:,} transcript words · ~{inp / 1e6:.1f}M input + ~{out / 1e6:.1f}M output tokens")
    for m, (a, b) in PRICE.items():
        c = (inp * a + rubric * a * 0.1 + out * b) / 1e6 * 0.5
        print(f"  {m:18s} batch estimate ≈ ${c:,.2f}" + ("   <- selected" if m == args.model else ""))
    return cost


def submit(args):
    import anthropic
    reqs = list(requests(args.model, args.lectures))
    batch = anthropic.Anthropic().messages.batches.create(requests=reqs)
    STATE.write_text(json.dumps({"batch_id": batch.id, "model": args.model, "requests": len(reqs)}))
    print(f"batch {batch.id}: {len(reqs)} requests submitted ({args.model})")


def collect(args):
    import anthropic
    client, state = anthropic.Anthropic(), json.loads(STATE.read_text())
    while (b := client.messages.batches.retrieve(state["batch_id"])).processing_status != "ended":
        print(f"{b.processing_status}: {b.request_counts.processing} processing", flush=True)
        time.sleep(60)
    rows, failed = [], 0
    for r in client.messages.batches.results(state["batch_id"]):
        lid = r.custom_id.split("|")[0]
        if r.result.type != "succeeded" or r.result.message.stop_reason != "end_turn":
            failed += 1
            continue
        text = next((c.text for c in r.result.message.content if c.type == "text"), "{}")
        for item in json.loads(text).get("minutes", []):
            d = int(item["difficulty"])
            if 1 <= d <= 10:
                rows.append({"lecture_id": lid, "minute": int(item["minute"]), "difficulty": d, "model": state["model"]})
    df = pd.DataFrame(rows).drop_duplicates(["lecture_id", "minute"]).sort_values(["lecture_id", "minute"])
    df.to_csv(OUT, index=False)
    print(f"{len(df):,} minute ratings for {df.lecture_id.nunique()} lectures -> {OUT} ({failed} requests failed)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["estimate", "submit", "collect"])
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--lectures", type=int, help="only the first N lectures (trial run)")
    a = ap.parse_args()
    {"estimate": estimate, "submit": submit, "collect": collect}[a.step](a)
