"""DPO on human vetting preferences (your edits and picks), not on a reward formula.

radio_ready.dpo ranks the SFT model's own samples by a hand-weighted constraint reward. This
module instead learns from annotations/vetting.csv, line by line:
  edit pairs   a proposal you marked "edited" (rejected) against the version you wrote for that
               line and liked or superliked (chosen): the version written while vetting a proposal
               of the same source when there is one, else every version of yours for that line.
               Older sheets stored your line on the proposal's row (edit_diff): that row gives
               the pair directly. A rejected side that is empty or the explicit original is
               dropped, and a line gives at most MAX_PAIRS pairs.
  pick pairs   in pick mode, the option you chose (like / superlike) against each option shown
               beside it (not_chosen).
  accepted     every line version you liked or superliked as written; these have no rejected
               side and only get the NLL term below.
Dislikes are not used: many mean "a copy of a swap I already liked", not "a bad line". The
original (explicit) line is never a rejected side: it only appears in the prompt.

Each line is placed in its section, as the section-level SFT adapters see it: the prompt is the
original section (radio_ready.sft.example, controls from the original only), and the completion
is the section with that line replaced. The other lines are context, taken from the first vetted
pair of the section in pairs/final.jsonl when it has one (a clean version), else the original;
only the tokens of the vetted line carry loss, so the context lines are never trained.

Loss per item (w = --superlike-weight when the chosen line was superliked, else 1):
  pair      w * ( -log sigmoid(beta * [(log pi - log ref)(chosen) - (log pi - log ref)(rejected)])
                  + alpha * NLL(chosen line, mean per token) )
  accepted  w * alpha * NLL(line)
The NLL term keeps DPO from lowering the probability of the chosen line along with the rejected
one (the pairwise objective alone is not bounded below).

Optimizer: batch size 1. Adafactor with a fixed learning rate (no first moment, factored second
moment; as on the jacob/small-batch line-level SFT runs), or AdamW with beta2 rescaled to a
half-life in sequences: beta2 ** (1 / --beta2-batch).

Splits: by artist (radio_ready.labels.artist_split, as the pairs), and never an evaluation
section (data/processed/eval_sections.jsonl) or a section reserved for commercial evaluation.
Test-split items are never trained on; `agree` reports on them.

Commands (adapters are folders under outputs/sft_models):
  pairs  python experiments/failed/human_dpo.py pairs          writes outputs/human_dpo/items.jsonl
  train  python experiments/failed/human_dpo.py train --adapter rr_controlled_stage2 --name hdpo
         [--optimizer adafactor|adamw] [--beta 0.1] [--alpha 0.2] [--superlike-weight 2]
  final  train ... --train-splits train val --max-steps <best step of the validated run>
  agree  python experiments/failed/human_dpo.py agree --adapter hdpo [--split test]
         share of pairs where the adapter gives your chosen line a higher mean per-token
         log-probability than the rejected one (run it on the SFT adapter too, for the baseline)

Outputs (gitignored: they hold lyrics): outputs/human_dpo/items.jsonl, and the adapter in
outputs/sft_models/<name>/, same layout as an SFT one.

Smoke test: train --max-steps 3 --max-items 20.
"""

import argparse
import csv
import json
import math
import random
import time
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from radio_ready import paths
from radio_ready.dpo import adapter_config, dpo_terms, prompt_for
from radio_ready.train import IGNORE, MODELS_DIR, collate, load_model, trained_state

OUT_DIR = paths.OUTPUTS / "human_dpo"
ITEMS = OUT_DIR / "items.jsonl"
SHEET = paths.ROOT / "annotations" / "vetting.csv"
FINAL = paths.ROOT / "pairs" / "final.jsonl"
ACCEPT = ("like", "superlike")
MAX_PAIRS = 4  # per line, so one heavily vetted line does not dominate
REWARD = OUT_DIR / "reward_weights.json"
ONPOLICY = OUT_DIR / "onpolicy"
ITEMS_ONPOLICY = OUT_DIR / "items_onpolicy.jsonl"
ITEMS_JUDGE = OUT_DIR / "items_judge.jsonl"  # on-policy pairs ranked by judge.py
FEATURES = ["clean", "sim", "syl", "rhyme"]


# --- items from the vetting sheet ---------------------------------------------------------------

def source_names(row: dict) -> set[str]:
    return {s.split(":")[0].strip() for s in row.get("sources", "").split(";") if s.strip()}


def is_yours(row: dict) -> bool:
    return "your version" in row.get("sources", "")


def build_items() -> list[dict]:
    from radio_ready.commercial import reserved_ids
    from radio_ready.eval_set import EVAL_SECTIONS_JSONL
    from radio_ready.labels import artist_split
    from radio_ready.linediff import apply
    from radio_ready.pairs import load_sections

    sections = load_sections()
    excluded = set(reserved_ids()) | {json.loads(l)["id"] for l in open(EVAL_SECTIONS_JSONL,
                                                                         encoding="utf-8")
                                      if l.strip()}
    context = {}
    for p in map(json.loads, open(FINAL, encoding="utf-8")):
        context.setdefault(p["id"], p["rewrite"])

    with open(SHEET, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["verdict"]]
    by_line = defaultdict(list)
    for r in rows:
        by_line[(r["id"], int(r["line"]) - 1)].append(r)

    items, skipped = [], Counter()
    for (sid, n), group in by_line.items():
        if sid not in sections or sid.startswith("syn-"):
            skipped["no section / synthetic"] += 1
            continue
        if sid in excluded:
            skipped["evaluation or reserved section"] += 1
            continue
        source, rec = sections[sid]
        original = rec["lines"]
        if not 0 <= n < len(original):
            skipped["line out of range"] += 1
            continue
        split = rec.get("split") if source == "kidzbop" else artist_split(rec["artist"])
        ctx = context.get(sid)
        ctx = ctx if ctx and len(ctx) == len(original) else original

        def text(r, col="rewrite_diff"):
            return apply(original[n], json.loads(r[col])) if r.get(col) else ""

        base = {"id": sid, "line": n, "split": split, "original": original, "context": ctx}
        seen = set()

        def add(kind, chosen, rejected, verdict):
            if not chosen or chosen == rejected or (kind, chosen, rejected) in seen:
                return
            # a rejected side must be a real proposal: not empty (a line no source rewrote)
            # and not the explicit original itself
            if rejected is not None and (not rejected.strip() or rejected == original[n]):
                skipped["rejected side empty or the original"] += 1
                return
            if rejected is not None and sum(k != "accepted" for k, _, _ in seen) >= MAX_PAIRS:
                skipped[f"pairs past {MAX_PAIRS} for one line"] += 1
                return
            seen.add((kind, chosen, rejected))
            items.append(dict(base, kind=kind, chosen=chosen, rejected=rejected,
                              superlike=verdict == "superlike"))

        yours = [r for r in group if is_yours(r) and r["verdict"] in ACCEPT]
        for e in (r for r in group if r["verdict"] == "edited"):
            match = [y for y in yours if source_names(y) & source_names(e)] or yours
            for y in match:
                add("edit", text(y), text(e), y["verdict"])
        for r in group:  # older sheets: your line on the proposal's row
            if r.get("edit_diff") and r["verdict"] in ACCEPT:
                add("edit", text(r, "edit_diff"), text(r), r["verdict"])
        shown = [r for r in group if r["verdict"] == "not_chosen"]
        for c in (r for r in group if r["verdict"] in ACCEPT and not is_yours(r)) if shown else []:
            for s in shown:
                add("pick", text(c), text(s), c["verdict"])
        for r in group:
            if r["verdict"] in ACCEPT:
                add("accepted", text(r, "edit_diff") or text(r), None, r["verdict"])
    if skipped:
        print("lines skipped: " + ", ".join(f"{k} {v}" for k, v in skipped.items()))
    return items


def pairs_cmd(args) -> None:
    items = build_items()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(ITEMS, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    c = Counter((it["kind"], it["split"]) for it in items)
    for kind in ("edit", "pick", "accepted"):
        print(f"{kind:9s} " + "  ".join(f"{s} {c[(kind, s)]}" for s in ("train", "val", "test"))
              + f"  (superlike: {sum(it['superlike'] for it in items if it['kind'] == kind)})")
    print(f"items: {ITEMS}")


# --- encoding -----------------------------------------------------------------------------------

def encode_line(tok, prompt: str, lines: list[str], n: int, max_len: int) -> dict | None:
    """Prompt + section completion; labels only on line n (and its newline / EOS)."""
    before = "".join(l + "\n" for l in lines[:n])
    target = lines[n] + ("\n" if n < len(lines) - 1 else "")
    after = "\n".join(lines[n + 1:])
    ids = lambda s: tok(s, add_special_tokens=False)["input_ids"] if s else []
    src, pre, tgt, post = ids(prompt) + [], ids(before), ids(target), ids(after)
    if n == len(lines) - 1:
        tgt = tgt + [tok.eos_token_id]
    else:
        post = post + [tok.eos_token_id]
    seq = src + pre + tgt + post
    if len(seq) > max_len:
        return None
    labels = [IGNORE] * (len(src) + len(pre)) + tgt + [IGNORE] * len(post)
    return {"input_ids": seq, "labels": labels}


def encode_item(tok, cfg, it, detector, max_len) -> dict | None:
    prompt = prompt_for(tok, cfg, it["original"], detector)
    if it["line"] is None:  # an on-policy section pair: loss on the whole completion
        from radio_ready.dpo import encode_pair

        w, l = (encode_pair(tok, prompt, it[k], max_len) for k in ("chosen", "rejected"))
        return {"chosen": w, "rejected": l, "kind": it["kind"], "superlike": False} \
            if w and l else None

    def side(line):
        lines = list(it["context"])
        lines[it["line"]] = line
        return encode_line(tok, prompt, lines, it["line"], max_len)

    w = side(it["chosen"])
    l = side(it["rejected"]) if it["rejected"] is not None else None
    if w is None or (it["rejected"] is not None and l is None):
        return None
    return {"chosen": w, "rejected": l, "kind": it["kind"], "superlike": it["superlike"]}


def line_logps(model, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Summed and per-token mean log-probability of the labelled tokens of each row."""
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    logits, labels = logits[:, :-1].float(), batch["labels"][:, 1:]
    mask = labels != IGNORE
    logp = torch.gather(F.log_softmax(logits, -1), 2, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    total = (logp * mask).sum(-1)
    return total, total / mask.sum(-1).clamp(min=1)


def sides(d):
    return [d["chosen"]] + ([d["rejected"]] if d["rejected"] is not None else [])


@torch.no_grad()
def reference(model, data, pad_id, device) -> None:
    model.eval()
    for d in data:
        if d["rejected"] is not None:
            d["ref"] = line_logps(model, collate(sides(d), pad_id, device))[0].tolist()
    model.train()


@torch.no_grad()
def evaluate_pairs(model, data, pad_id, device, beta) -> dict:
    """DPO loss and implicit-reward accuracy (needs ref), and agreement: mean per-token
    log-prob of chosen > rejected under the model itself."""
    pairs = [d for d in data if d["rejected"] is not None]
    if not pairs:
        return {}
    model.eval()
    losses, accs, agree = [], [], []
    for d in pairs:
        total, mean = line_logps(model, collate(sides(d), pad_id, device))
        agree.append(float(mean[0] > mean[1]))
        if "ref" in d:
            loss, acc, _ = dpo_terms(total.view(1, 2), torch.tensor([d["ref"]], device=device),
                                     beta)
            losses.append(loss.item())
            accs.append(acc.item())
    model.train()
    out = {"pairs": len(pairs), "agree": round(float(np.mean(agree)), 4)}
    if losses:
        out.update(dpo_loss=round(float(np.mean(losses)), 4), dpo_acc=round(float(np.mean(accs)), 4))
    return out


# --- training -----------------------------------------------------------------------------------

def load_items(split: str | None = None, path=None) -> list[dict]:
    path = path or ITEMS
    if not path.exists():
        raise SystemExit(f"{path} is missing: run `pairs` (or `onpolicy`) first")
    items = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return [it for it in items if split is None or it["split"] == split]


# --- v2: a reward fitted to your pairs, on-policy pairs -----------------------------------------

def pair_features(items: list[dict]) -> np.ndarray:
    """Per pair: radio_ready.dpo's line-level reward parts of chosen minus rejected."""
    from radio_ready.explicit import ExplicitDetector
    from radio_ready.scoring import Similarity, Toxicity
    from radio_ready.text import end_rhyme_kept, syllables

    det = ExplicitDetector()
    orig = [it["original"][it["line"]] for it in items]
    sims = {k: Similarity().pairwise(orig, [it[k] for it in items]) for k in ("chosen", "rejected")}
    tox = Toxicity()
    toxs = {k: tox.score([it[k] for it in items]) for k in ("chosen", "rejected")}

    def f(o, x, sim, t):
        return [float(not det.find(x) and t < 0.5), float(sim), float(syllables(x) == syllables(o)),
                float(end_rhyme_kept(o, x))]

    return np.array([np.subtract(f(o, it["chosen"], sims["chosen"][i], toxs["chosen"][i]),
                                 f(o, it["rejected"], sims["rejected"][i], toxs["rejected"][i]))
                     for i, (o, it) in enumerate(zip(orig, items))])


def bradley_terry(X: np.ndarray, l2: float = 0.01, iters: int = 5000) -> np.ndarray:
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        w -= 0.5 * (((p - 1)[:, None] * X).mean(0) + l2 * w)
    return w


def fit(args) -> None:
    """Fit the weights of radio_ready.dpo's reward (clean, sim, syl, rhyme) to your pairs with a
    Bradley-Terry model, P(chosen > rejected) = sigmoid(w . (parts_chosen - parts_rejected)).
    A negative sim weight is set to 0 and the rest refitted: rewarding distance from the original
    would let an on-policy policy drop meaning to gain reward. Scaled so sum |w| = 5, as the hand
    weights (clean 2, sim 1, syl 1, rhyme 1); keep (section-level, not in line pairs) stays 0.5."""
    from radio_ready.dpo import WEIGHTS

    pairs = [it for it in load_items() if it["rejected"] is not None]
    X, split = pair_features(pairs), np.array([it["split"] for it in pairs])
    train = split == "train"
    w = bradley_terry(X[train])
    raw = dict(zip(FEATURES, np.round(w, 3).tolist()))
    if w[1] < 0:
        keep = [0, 2, 3]
        w = np.zeros(4)
        w[keep] = bradley_terry(X[train][:, keep])
    w = w / np.abs(w).sum() * 5
    hand = np.array([WEIGHTS[k] for k in FEATURES])
    acc = lambda v, m: round(float(np.mean(X[m] @ v > 0)), 3)
    report = {"weights": dict(zip(FEATURES, np.round(w, 3).tolist()), keep=WEIGHTS["keep"]),
              "unconstrained": raw,
              **{f"{s}_agree": {"hand": acc(hand, split == s), "fitted": acc(w, split == s),
                                "pairs": int((split == s).sum())} for s in ("train", "val", "test")}}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REWARD.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def onpolicy(args) -> None:
    """Sample the SFT adapter on the vetted sections (radio_ready.dpo sample), score the samples
    with the fitted weights (radio_ready.dpo score, its outputs kept under outputs/human_dpo), and
    pair best against worst per section (radio_ready.dpo make_pairs)."""
    from radio_ready import dpo

    dpo.DPO_DIR = ONPOLICY  # never touch outputs/dpo (the hand-weighted runs)
    ns = argparse.Namespace
    path = ONPOLICY / args.adapter / "candidates_pairs.jsonl"
    if not path.exists() or args.resample:
        dpo.sample(ns(adapter=args.adapter, input="pairs", splits=["train", "val"],
                      samples=args.samples, temperature=1.0, top_p=0.9, batch_size=args.batch_size,
                      max_new_tokens=400, limit=args.limit, seed=42))
        torch.cuda.empty_cache()
    if args.scorer == "judge":  # the LLM judge ranks the candidates instead of the reward formula
        from judge import judge_rewards

        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        judge_rewards(rows, args.judge_model, args.judge_batch_size)
        out_items = ITEMS_JUDGE
    else:
        weights = json.loads(REWARD.read_text())["weights"]
        hand_total = dpo.total
        dpo.total = lambda parts, _w=None: hand_total(parts, weights)
        dpo.score(ns(adapter=args.adapter, input="pairs"))
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        out_items = ITEMS_ONPOLICY
    pairs = dpo.make_pairs(rows, args.pairs_per_prompt, args.min_margin)
    with open(out_items.with_name(out_items.stem + "_candidates.jsonl"), "w",
              encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_items, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps({"id": p["id"], "split": p["split"], "original": p["original"],
                                "line": None, "context": None, "kind": "onpolicy",
                                "chosen": p["chosen"], "rejected": p["rejected"],
                                "superlike": False}, ensure_ascii=False) + "\n")
    print(f"on-policy pairs: " + ", ".join(f"{s} {sum(p['split'] == s for p in pairs)}"
                                           for s in ("train", "val")) + f"; {out_items}")


def make_optimizer(args, params):
    if args.optimizer == "adafactor":
        # fixed learning rate: Adafactor's relative step scales updates by the weights' size,
        # and LoRA's B matrices start at zero, so they would not move
        from transformers.optimization import Adafactor

        return Adafactor(params, lr=args.lr, scale_parameter=False, relative_step=False,
                         warmup_init=False, weight_decay=0.0), None
    beta2 = args.beta2 ** (1 / args.beta2_batch) if args.beta2_batch else args.beta2
    return torch.optim.AdamW(params, lr=args.lr, betas=(args.beta1, beta2),
                             weight_decay=0.0), beta2


def train(args) -> None:
    from radio_ready.explicit import ExplicitDetector

    cfg = adapter_config(args.adapter)
    tok, model, device = load_model(cfg, MODELS_DIR / args.adapter, train=True)
    detector = ExplicitDetector()
    rng = random.Random(args.seed)
    data = {}
    for split in ("train", "val"):
        # final mode: train on every split in --train-splits, no validation (fixed step count)
        path = {"onpolicy": ITEMS_ONPOLICY, "judge": ITEMS_JUDGE}.get(args.items, ITEMS)
        items = ([it for s in args.train_splits for it in load_items(s, path)] if split == "train"
                 else [] if "val" in args.train_splits else load_items(split, path))
        if args.no_accepted:
            items = [it for it in items if it["kind"] != "accepted"]
        if args.max_items:
            rng.shuffle(items)
            items = items[: args.max_items]
        data[split] = [e for e in (encode_item(tok, cfg, it, detector, args.max_len)
                                   for it in items) if e]
    # your val pairs (line level), logged at every check in either mode; selection stays on
    # data["val"], so in on-policy mode these are never used to pick the checkpoint
    human_val = [e for e in (encode_item(tok, cfg, it, detector, args.max_len)
                             for it in load_items("val") if it["rejected"] is not None) if e]
    count = lambda s, k: sum(d["kind"] == k for d in data[s])
    print("items: " + "; ".join(f"{s} edit {count(s, 'edit')}, pick {count(s, 'pick')}, "
                                 f"accepted {count(s, 'accepted')}, on-policy {count(s, 'onpolicy')}"
                                 for s in data), flush=True)
    reference(model, data["train"] + data["val"], tok.pad_token_id, device)

    def human():
        return {f"human_val_{k}": v for k, v in
                evaluate_pairs(model, human_val, tok.pad_token_id, device, args.beta).items()
                if k in ("agree", "pairs")}

    out = MODELS_DIR / args.name
    out.mkdir(parents=True, exist_ok=True)
    params = [p for p in model.parameters() if p.requires_grad]
    optim, beta2 = make_optimizer(args, params)
    steps = min(args.max_steps or 10**9, args.epochs * len(data["train"]))
    new_cfg = dict(cfg, resume=args.adapter, human_dpo={
        "optimizer": args.optimizer, "beta2": beta2, "lr": args.lr, "beta": args.beta,
        "alpha": args.alpha, "superlike_weight": args.superlike_weight, "epochs": args.epochs,
        "steps": steps, "accepted": not args.no_accepted, "train_splits": args.train_splits,
        "train": {k: count("train", k) for k in ("edit", "pick", "accepted")},
        "val": {k: count("val", k) for k in ("edit", "pick", "accepted")}})
    (out / "config.json").write_text(json.dumps(new_cfg, indent=2))

    log = open(out / "train_log.jsonl", "w", encoding="utf-8")
    val = evaluate_pairs(model, data["val"], tok.pad_token_id, device, args.beta)
    hv = human() if args.items != "human" else {}
    log.write(json.dumps({"step": 0, **{f"val_{k}": v for k, v in val.items()}, **hv}) + "\n")
    print(f"step 0 (the SFT adapter): val {val} {hv}", flush=True)
    best = val.get("dpo_loss", math.inf)
    torch.save(trained_state(model), out / "lora.pt")
    step, started, window = 0, time.time(), []
    while step < steps:
        order = list(range(len(data["train"])))
        rng.shuffle(order)
        for i in order:
            d = data["train"][i]
            weight = args.superlike_weight if d["superlike"] else 1.0
            total, mean = line_logps(model, collate(sides(d), tok.pad_token_id, device))
            nll = -mean[0]
            if d["rejected"] is not None:
                dpo, acc, _ = dpo_terms(total.view(1, 2), torch.tensor([d["ref"]], device=device),
                                        args.beta)
                loss = weight * (dpo + args.alpha * nll)
                window.append((dpo.item(), acc.item(), nll.item()))
            else:
                loss = weight * args.alpha * nll
                window.append((math.nan, math.nan, nll.item()))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optim.step()
            optim.zero_grad(set_to_none=True)
            step += 1
            if step % args.eval_every == 0 or step == steps:
                w = np.array(window, dtype=float)
                entry = {"step": step, "train_dpo": round(float(np.nanmean(w[:, 0])), 4),
                         "train_acc": round(float(np.nanmean(w[:, 1])), 3),
                         "train_nll": round(float(np.nanmean(w[:, 2])), 4)}
                window = []
                val = evaluate_pairs(model, data["val"], tok.pad_token_id, device, args.beta)
                entry.update({f"val_{k}": v for k, v in val.items()})
                if args.items != "human":
                    entry.update(human())
                if val.get("dpo_loss", -math.inf) < best:
                    best = val["dpo_loss"]
                    torch.save(trained_state(model), out / "lora.pt")
                log.write(json.dumps(entry) + "\n")
                log.flush()
                print(f"step {step}/{steps}: {entry} ({(time.time() - started) / 60:.1f} min)",
                      flush=True)
            if step >= steps:
                break
    new_cfg["human_dpo"].update({"steps_run": step, "best_val_dpo_loss": best,
                                 "minutes": round((time.time() - started) / 60, 1)})
    (out / "config.json").write_text(json.dumps(new_cfg, indent=2))
    print(f"best val DPO loss {best:.4f}; adapter: {out}")


@torch.no_grad()
def agree(args) -> None:
    from radio_ready.explicit import ExplicitDetector

    cfg = adapter_config(args.adapter)
    tok, model, device = load_model(cfg, MODELS_DIR / args.adapter, train=False)
    detector = ExplicitDetector()
    items = [it for it in load_items(args.split) if it["rejected"] is not None]
    data = [e for e in (encode_item(tok, cfg, it, detector, args.max_len) for it in items) if e]
    res = evaluate_pairs(model, data, tok.pad_token_id, device, beta=0.1)
    by_kind = {}
    for kind in ("edit", "pick"):
        sub = [d for d in data if d["kind"] == kind]
        if sub:
            by_kind[kind] = evaluate_pairs(model, sub, tok.pad_token_id, device, beta=0.1)
    print(json.dumps({"adapter": args.adapter, "split": args.split, **res, "by_kind": by_kind}))


def main() -> None:
    parser = argparse.ArgumentParser(description="DPO on human vetting preferences.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pairs")
    t = sub.add_parser("train")
    t.add_argument("--adapter", required=True, help="the SFT adapter (policy start and reference)")
    t.add_argument("--name", required=True)
    t.add_argument("--optimizer", choices=["adafactor", "adamw"], default="adafactor")
    t.add_argument("--lr", type=float, default=5e-5)
    t.add_argument("--beta", type=float, default=0.1)
    t.add_argument("--alpha", type=float, default=0.2, help="weight of the NLL term")
    t.add_argument("--superlike-weight", type=float, default=2.0)
    t.add_argument("--beta1", type=float, default=0.9)
    t.add_argument("--beta2", type=float, default=0.999)
    t.add_argument("--beta2-batch", type=float, default=None,
                   help="AdamW: the batch size --beta2 was tuned for; rescaled to batch size 1")
    t.add_argument("--epochs", type=int, default=1)
    t.add_argument("--max-steps", type=int, default=None)
    t.add_argument("--max-items", type=int, default=None, help="per split (smoke tests)")
    t.add_argument("--no-accepted", action="store_true", help="pairs only, no NLL-only lines")
    t.add_argument("--items", choices=["human", "onpolicy", "judge"], default="human",
                   help="onpolicy: the pairs written by `onpolicy` (v2)")
    t.add_argument("--train-splits", nargs="+", default=["train"],
                   choices=["train", "val", "test"],
                   help="final run: e.g. train val, with --max-steps from a validated run; "
                        "with val in it there is no validation and the last step is saved")
    t.add_argument("--eval-every", type=int, default=50)
    t.add_argument("--max-len", type=int, default=768)
    t.add_argument("--seed", type=int, default=0)
    sub.add_parser("fit")
    o = sub.add_parser("onpolicy")
    o.add_argument("--adapter", required=True)
    o.add_argument("--samples", type=int, default=8)
    o.add_argument("--batch-size", type=int, default=4)
    o.add_argument("--pairs-per-prompt", type=int, default=2)
    o.add_argument("--min-margin", type=float, default=0.5)
    o.add_argument("--limit", type=int, default=None)
    o.add_argument("--resample", action="store_true")
    o.add_argument("--scorer", choices=["reward", "judge"], default="judge")
    o.add_argument("--judge-model", default="Qwen/Qwen2.5-7B-Instruct")
    o.add_argument("--judge-batch-size", type=int, default=4)
    a = sub.add_parser("agree")
    a.add_argument("--adapter", required=True)
    a.add_argument("--split", default="test", choices=["train", "val", "test"])
    a.add_argument("--max-len", type=int, default=768)
    args = parser.parse_args()
    {"pairs": pairs_cmd, "train": train, "agree": agree, "fit": fit,
     "onpolicy": onpolicy}[args.cmd](args)


if __name__ == "__main__":
    main()
