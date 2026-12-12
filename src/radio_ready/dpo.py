"""Constraint-aware preference optimization (DPO) of an SFT adapter, and best-of-N reranking.

Stage 2 of the proposal: sample N candidates per training input from the SFT model, score each
with a constraint reward, pair a high-reward candidate (chosen) with a low-reward one
(rejected) for the same input, and train with DPO (Rafailov et al., 2023), implemented here.

Reward of a candidate rewrite y of the original section x (higher is better):
    R = w_clean * nontoxic + w_sim * sim + w_syl * syl + w_rhyme * rhyme + w_keep * keep
  nontoxic  1 if y has no detected explicit word (radio_ready.explicit) and the filter toxicity
            model (scoring.Toxicity, unbiased-toxic-roberta) gives P(toxic) < 0.5, else 0
  sim       cosine of the changed lines with their originals (scoring.Similarity,
            all-distilroberta; 1 if nothing changed)
  syl       share of changed lines with exactly the original syllable count (1 if none)
  rhyme     share of changed lines whose end word is kept or rhymes (text.end_rhyme_kept)
  keep      share of the lines without an explicit word that are copied unchanged
A candidate with the wrong number of lines gets R = -1. The reward uses the filtering models,
not the evaluation models (LaBSE, s-nlp toxicity classifier), so DPO and reranking are not
trained or tuned on the evaluation metric.

DPO: the policy starts from the SFT adapter (its LoRA and control-token weights are trained
further); the reference is the same SFT adapter, frozen. Its sequence log-probabilities are
computed once before training. For a pair (y_w, y_l) of prompt x:
    L = -log sigmoid(beta * [(log pi(y_w|x) - log ref(y_w|x)) - (log pi(y_l|x) - log ref(y_l|x))])
with log pi(y|x) the summed log-probability of the completion tokens (and EOS).

Commands (adapters are folders under outputs/sft_models):
  sample  python -m radio_ready.dpo sample --adapter ctrl_stage2 [--splits train val] [--samples 8]
          (default input: the vetted lyric pairs, pairs/final.jsonl; --input eval samples the
           evaluation sections, data/processed/eval_sections.jsonl, for reranking)
  score   python -m radio_ready.dpo score --adapter ctrl_stage2 [--input pairs|eval]
  train   python -m radio_ready.dpo train --adapter ctrl_stage2 --name ctrl_dpo [--beta 0.1]
  rerank  python -m radio_ready.dpo rerank --adapter ctrl_stage2   (needs sample + score on eval)

Outputs:
  outputs/dpo/<adapter>/candidates_<input>.jsonl  candidates (and, after score, their rewards)
  outputs/dpo/<adapter>/pairs_<split>.jsonl        chosen/rejected pairs used by train
  outputs/sft_models/<name>/                       the DPO adapter, same layout as an SFT one
                                                   (radio_ready.train predict and
                                                   experiments/sft/eval_adapters.py read it)
  outputs/systems/sft-<adapter>-best<N>_eval_sections.jsonl  reranked rewrites (rerank)

Smoke test: --limit 4 --samples 2 on sample, --max-steps 3 on train.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from radio_ready import paths
from radio_ready.eval_set import EVAL_SECTIONS_JSONL, SYSTEMS_DIR
from radio_ready.train import (IGNORE, MODELS_DIR, collate, format_prompt, load_model,
                               parse_completion, trained_state)

DPO_DIR = paths.OUTPUTS / "dpo"
PAIRS_JSONL = paths.ROOT / "pairs" / "final.jsonl"
WEIGHTS = {"clean": 2.0, "sim": 1.0, "syl": 1.0, "rhyme": 1.0, "keep": 0.5}
INVALID = -1.0
TOXIC = 0.5


# --- inputs -------------------------------------------------------------------------------------

def load_inputs(which: str, splits: list[str], limit: int | None) -> list[dict]:
    """[{id, split, original}] of the vetted lyric pairs (by split) or of the eval sections."""
    from radio_ready.commercial import reserved_ids

    if which == "eval":
        rows = [json.loads(l) for l in open(EVAL_SECTIONS_JSONL, encoding="utf-8") if l.strip()]
        out = [{"id": r["id"], "split": r.get("eval_group", "eval"), "original": r["lines"]}
               for r in rows]
    else:
        reserved, seen, out = reserved_ids(), set(), []
        for p in map(json.loads, open(PAIRS_JSONL, encoding="utf-8")):
            # one input per section (a section may have several vetted versions); never a
            # reserved section, never the test split
            if p["split"] in splits and p["id"] not in reserved and p["id"] not in seen:
                seen.add(p["id"])
                out.append({"id": p["id"], "split": p["split"], "original": p["original"]})
    return out[:limit] if limit else out


def prompt_for(tok, cfg: dict, original: list[str], detector) -> str:
    from radio_ready.sft import example

    pair = {"id": "", "source": "genius", "split": "test", "original": original,
            "rewrite": original}
    return format_prompt(tok, cfg, example(pair, cfg["controls"], detector)["prompt"])


def adapter_config(adapter: str) -> dict:
    return json.loads((MODELS_DIR / adapter / "config.json").read_text())


# --- sample -------------------------------------------------------------------------------------

@torch.no_grad()
def sample(args) -> None:
    from radio_ready.explicit import ExplicitDetector

    cfg = adapter_config(args.adapter)
    tok, model, device = load_model(cfg, MODELS_DIR / args.adapter, train=False)
    tok.padding_side = "left"
    detector = ExplicitDetector()
    inputs = load_inputs(args.input, args.splits, args.limit)
    out = DPO_DIR / args.adapter / f"candidates_{args.input}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    started = time.time()
    with open(out, "w", encoding="utf-8") as f:
        for i in range(0, len(inputs), args.batch_size):
            batch = inputs[i : i + args.batch_size]
            prompts = [prompt_for(tok, cfg, r["original"], detector) for r in batch]
            enc = tok(prompts, return_tensors="pt", padding=True,
                      add_special_tokens=False).to(device)
            gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=True,
                                 temperature=args.temperature, top_p=args.top_p,
                                 num_return_sequences=args.samples,
                                 pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for j, r in enumerate(batch):
                cands = [{"raw": t.strip(), "lines": parse_completion(t, len(r["original"]))}
                         for t in texts[j * args.samples:(j + 1) * args.samples]]
                f.write(json.dumps(dict(r, candidates=cands), ensure_ascii=False) + "\n")
            print(f"{min(i + args.batch_size, len(inputs))}/{len(inputs)} "
                  f"({(time.time() - started) / 60:.1f} min)", flush=True)
    print(f"candidates: {out}")


# --- score --------------------------------------------------------------------------------------

def changed(original: list[str], lines: list[str]) -> list[tuple[str, str]]:
    return [(a, b) for a, b in zip(original, lines) if a != b]


def reward_parts(original: list[str], lines: list[str] | None, detector, sim: float,
                 tox: float) -> dict:
    from radio_ready.text import end_rhyme_kept, syllables

    if lines is None:
        return {"valid": False}
    ch = changed(original, lines)
    unflagged = [i for i, l in enumerate(original) if not detector.find(l)]
    return {
        "valid": True,
        "clean": float(not detector.find("\n".join(lines)) and tox < TOXIC),
        "sim": sim if ch else 1.0,
        "syl": float(np.mean([syllables(a) == syllables(b) for a, b in ch])) if ch else 1.0,
        "rhyme": float(np.mean([end_rhyme_kept(a, b) for a, b in ch])) if ch else 1.0,
        "keep": float(np.mean([original[i] == lines[i] for i in unflagged])) if unflagged else 1.0,
    }


def total(parts: dict, weights: dict = WEIGHTS) -> float:
    if not parts["valid"]:
        return INVALID
    return round(sum(w * parts[k] for k, w in weights.items()), 4)


def score(args) -> None:
    from radio_ready.explicit import ExplicitDetector
    from radio_ready.scoring import Similarity, Toxicity

    path = DPO_DIR / args.adapter / f"candidates_{args.input}.jsonl"
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    detector = ExplicitDetector()
    # one pass of each model over every distinct text
    pairs, sections = set(), set()
    for r in rows:
        for c in r["candidates"]:
            if c["lines"] is not None:
                ch = changed(r["original"], c["lines"])
                if ch:
                    pairs.add(("\n".join(a for a, _ in ch), "\n".join(b for _, b in ch)))
                sections.add("\n".join(c["lines"]))
    pairs, sections = sorted(pairs), sorted(sections)
    sims = dict(zip(pairs, Similarity().pairwise([a for a, _ in pairs], [b for _, b in pairs])
                    .tolist())) if pairs else {}
    toxs = dict(zip(sections, Toxicity().score(sections).tolist())) if sections else {}
    for r in rows:
        for c in r["candidates"]:
            if c["lines"] is None:
                c["parts"], c["reward"] = {"valid": False}, INVALID
                continue
            ch = changed(r["original"], c["lines"])
            key = ("\n".join(a for a, _ in ch), "\n".join(b for _, b in ch))
            c["parts"] = reward_parts(r["original"], c["lines"], detector,
                                      float(sims.get(key, 1.0)), toxs["\n".join(c["lines"])])
            c["reward"] = total(c["parts"])
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rewards = [c["reward"] for r in rows for c in r["candidates"]]
    valid = [c for r in rows for c in r["candidates"] if c["lines"] is not None]
    print(f"{len(rows)} inputs, {len(rewards)} candidates, {len(valid)} with the right line "
          f"count; mean reward {np.mean(rewards):.3f}, clean {np.mean([c['parts']['clean'] for c in valid] or [0]):.2f}")
    print(f"scored: {path}")


# --- pairs and DPO training ---------------------------------------------------------------------

def make_pairs(rows: list[dict], per_prompt: int, min_margin: float) -> list[dict]:
    """Best against worst candidate of each input (then second best against second worst...).
    The chosen side must have the right line count; identical texts are counted once."""
    out = []
    for r in rows:
        uniq = {}
        for c in r["candidates"]:
            text = "\n".join(c["lines"]) if c["lines"] is not None else c["raw"]
            if text and text not in uniq:
                uniq[text] = c
        ranked = sorted(uniq.items(), key=lambda kv: kv[1]["reward"], reverse=True)
        for k in range(min(per_prompt, len(ranked) // 2)):
            (w_text, w), (l_text, l) = ranked[k], ranked[-1 - k]
            if w["lines"] is None or w["reward"] - l["reward"] < min_margin:
                break
            out.append({"id": r["id"], "split": r["split"], "original": r["original"],
                        "chosen": w_text, "rejected": l_text,
                        "reward_chosen": w["reward"], "reward_rejected": l["reward"]})
    return out


def encode_pair(tok, prompt: str, completion: str, max_len: int) -> dict | None:
    src = tok(prompt, add_special_tokens=False)["input_ids"]
    tgt = tok(completion, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    if len(src) + len(tgt) > max_len:
        return None
    return {"input_ids": src + tgt, "labels": [IGNORE] * len(src) + tgt}


def sequence_logps(model, batch: dict) -> torch.Tensor:
    """Summed log-probability of the completion tokens of each row."""
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    logits, labels = logits[:, :-1].float(), batch["labels"][:, 1:]
    mask = labels != IGNORE
    logp = torch.gather(F.log_softmax(logits, -1), 2,
                        labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (logp * mask).sum(-1)


def dpo_terms(policy: torch.Tensor, ref: torch.Tensor, beta: float):
    """policy, ref: [n_pairs, 2] log-probs (chosen, rejected). Loss, accuracy, mean margin."""
    margin = beta * ((policy[:, 0] - ref[:, 0]) - (policy[:, 1] - ref[:, 1]))
    return -F.logsigmoid(margin).mean(), (margin > 0).float().mean(), margin.mean()


@torch.no_grad()
def reference_logps(model, data: list[dict], pad_id: int, device) -> None:
    model.eval()
    for d in data:
        d["ref"] = sequence_logps(model, collate([d["chosen"], d["rejected"]], pad_id, device)).tolist()
    model.train()


@torch.no_grad()
def validate(model, data: list[dict], pad_id: int, device, beta: float) -> tuple[float, float]:
    if not data:
        return math.nan, math.nan
    model.eval()
    losses, accs = [], []
    for d in data:
        pol = sequence_logps(model, collate([d["chosen"], d["rejected"]], pad_id, device))
        loss, acc, _ = dpo_terms(pol.view(1, 2), torch.tensor([d["ref"]], device=device), beta)
        losses.append(loss.item())
        accs.append(acc.item())
    model.train()
    return float(np.mean(losses)), float(np.mean(accs))


def train(args) -> None:
    cfg = adapter_config(args.adapter)
    rows = [json.loads(l) for l in open(DPO_DIR / args.adapter / "candidates_pairs.jsonl",
                                        encoding="utf-8") if l.strip()]
    if not rows or "reward" not in rows[0]["candidates"][0]:
        raise SystemExit("run `score` first")
    pairs = make_pairs(rows, args.pairs_per_prompt, args.min_margin)
    for split in ("train", "val"):
        with open(DPO_DIR / args.adapter / f"pairs_{split}.jsonl", "w", encoding="utf-8") as f:
            for p in pairs:
                if p["split"] == split:
                    f.write(json.dumps(p, ensure_ascii=False) + "\n")

    from radio_ready.explicit import ExplicitDetector

    tok, model, device = load_model(cfg, MODELS_DIR / args.adapter, train=True)
    detector = ExplicitDetector()

    def encode(p):
        prompt = prompt_for(tok, cfg, p["original"], detector)
        w, l = (encode_pair(tok, prompt, p[k], args.max_len) for k in ("chosen", "rejected"))
        return {"chosen": w, "rejected": l} if w and l else None

    data = {s: [e for e in (encode(p) for p in pairs if p["split"] == s) if e]
            for s in ("train", "val")}
    print(f"pairs: train {len(data['train'])}, val {len(data['val'])} "
          f"({len(pairs)} before the length limit)", flush=True)
    if not data["train"]:
        raise SystemExit("no training pairs (more samples, or a lower --min-margin)")
    reference_logps(model, data["train"] + data["val"], tok.pad_token_id, device)

    out = MODELS_DIR / args.name
    out.mkdir(parents=True, exist_ok=True)
    new_cfg = dict(cfg, resume=args.adapter, dpo={
        "beta": args.beta, "lr": args.lr, "epochs": args.epochs, "grad_accum": args.grad_accum,
        "pairs_per_prompt": args.pairs_per_prompt, "min_margin": args.min_margin,
        "weights": WEIGHTS, "train_pairs": len(data["train"]), "val_pairs": len(data["val"])})
    (out / "config.json").write_text(json.dumps(new_cfg, indent=2))

    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps = min(args.max_steps or 10**9,
                args.epochs * math.ceil(len(data["train"]) / args.grad_accum))
    warmup = max(1, int(0.1 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda s: min((s + 1) / warmup, max(0.0, (steps - s) / max(1, steps - warmup))))
    log = open(out / "train_log.jsonl", "w", encoding="utf-8")
    best, _ = validate(model, data["val"], tok.pad_token_id, device, args.beta)
    log.write(json.dumps({"step": 0, "val_loss": best}) + "\n")
    print(f"step 0: val loss {best:.4f} (log 2 = 0.6931 before any update)", flush=True)
    torch.save(trained_state(model), out / "lora.pt")  # the SFT weights, if nothing improves
    rng, step, started = random.Random(args.seed), 0, time.time()
    while step < steps:
        order = list(range(len(data["train"])))
        rng.shuffle(order)
        for k in range(0, len(order), args.grad_accum):
            group = [data["train"][i] for i in order[k : k + args.grad_accum]]
            stats = []
            for d in group:
                pol = sequence_logps(model, collate([d["chosen"], d["rejected"]],
                                                    tok.pad_token_id, device))
                loss, acc, margin = dpo_terms(pol.view(1, 2),
                                              torch.tensor([d["ref"]], device=device), args.beta)
                (loss / len(group)).backward()
                stats.append((loss.item(), acc.item(), margin.item()))
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optim.step()
            sched.step()
            optim.zero_grad(set_to_none=True)
            step += 1
            loss, acc, margin = np.mean(stats, axis=0)
            entry = {"step": step, "train_loss": round(float(loss), 4),
                     "train_acc": round(float(acc), 3), "margin": round(float(margin), 4),
                     "lr": sched.get_last_lr()[0]}
            if step % args.eval_every == 0 or step == steps:
                entry["val_loss"], entry["val_acc"] = validate(model, data["val"],
                                                               tok.pad_token_id, device, args.beta)
                if not data["val"] or entry["val_loss"] < best:
                    best = entry["val_loss"]
                    torch.save(trained_state(model), out / "lora.pt")
                print(f"step {step}/{steps}: train loss {loss:.4f} acc {acc:.2f} | val loss "
                      f"{entry['val_loss']:.4f} acc {entry['val_acc']:.2f} "
                      f"({(time.time() - started) / 60:.1f} min)", flush=True)
            log.write(json.dumps(entry) + "\n")
            log.flush()
            if step >= steps:
                break
    new_cfg.update({"steps": step, "best_val_loss": best,
                    "minutes": round((time.time() - started) / 60, 1)})
    (out / "config.json").write_text(json.dumps(new_cfg, indent=2))
    print(f"best val loss {best:.4f}; adapter: {out}")


# --- rerank -------------------------------------------------------------------------------------

def rerank(args) -> None:
    path = DPO_DIR / args.adapter / "candidates_eval.jsonl"
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if not rows or "reward" not in rows[0]["candidates"][0]:
        raise SystemExit("run `sample --input eval` and `score --input eval` first")
    n = len(rows[0]["candidates"])
    out = SYSTEMS_DIR / f"sft-{args.adapter}-best{n}_{Path(EVAL_SECTIONS_JSONL).stem}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    valid = 0
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            best = max(r["candidates"], key=lambda c: c["reward"])
            lines = best["lines"]
            valid += lines is not None
            f.write(json.dumps({"id": r["id"], "model": f"sft:{args.adapter}", "style": "sft",
                                "samples": n, "rerank": "reward", "reward": best["reward"],
                                "raw": best["raw"], "lines": lines,
                                "valid": lines is not None}, ensure_ascii=False) + "\n")
    print(f"best of {n} by reward: {valid}/{len(rows)} valid, output: {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="DPO on constraint rewards, and reranking.")
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--adapter", required=True)
    s.add_argument("--input", choices=["pairs", "eval"], default="pairs")
    s.add_argument("--splits", nargs="+", default=["train", "val"])
    s.add_argument("--samples", type=int, default=8)
    s.add_argument("--temperature", type=float, default=1.0)
    s.add_argument("--top-p", type=float, default=0.9)
    s.add_argument("--batch-size", type=int, default=4, help="inputs per batch (x samples)")
    s.add_argument("--max-new-tokens", type=int, default=400)
    s.add_argument("--limit", type=int, default=None)
    s.add_argument("--seed", type=int, default=42)
    c = sub.add_parser("score")
    c.add_argument("--adapter", required=True)
    c.add_argument("--input", choices=["pairs", "eval"], default="pairs")
    t = sub.add_parser("train")
    t.add_argument("--adapter", required=True, help="the SFT adapter (policy start and reference)")
    t.add_argument("--name", required=True, help="output folder under outputs/sft_models")
    t.add_argument("--beta", type=float, default=0.1)
    t.add_argument("--lr", type=float, default=2e-5)
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--grad-accum", type=int, default=8, help="pairs per optimizer step")
    t.add_argument("--pairs-per-prompt", type=int, default=2)
    t.add_argument("--min-margin", type=float, default=0.5, help="smallest reward gap of a pair")
    t.add_argument("--max-len", type=int, default=512)
    t.add_argument("--max-steps", type=int, default=None)
    t.add_argument("--eval-every", type=int, default=10)
    t.add_argument("--seed", type=int, default=42)
    r = sub.add_parser("rerank")
    r.add_argument("--adapter", required=True)
    args = parser.parse_args()
    {"sample": sample, "score": score, "train": train, "rerank": rerank}[args.command](args)


if __name__ == "__main__":
    main()
