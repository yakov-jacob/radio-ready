"""GRPO (group relative policy optimization) of an SFT adapter on unlabeled explicit sections.

The second stage of the proposal (after GEM): no human pairs. For each input section the
policy samples a group of G rewrites; each gets the constraint reward of radio_ready.dpo
(clean, similarity, syllables, rhyme, clean lines kept; -1 for a wrong line count), and its
advantage is its reward relative to the group. Two optional terms (--fresh, --fluent weights):
  fresh   share of the replaced explicit-word spans that bring in no stock swap (free.generic_v3:
          the per-word stock table mined from every run, the vetting sheet, Kidz Bop and the
          official clean versions; 1 if nothing was replaced). Pushes away from "stuff",
          "homie" and the like, which the unvetted pairs teach most.
  --sim-floor  similarity as a floor: full credit at or above it, less only below it, so the
          reward stops paying for the closest rewrite (a one-word stock swap) and only guards
          against meaning drift. With --weights, sim then keeps its hand weight.
  fluent  1 if every changed line reads about as well as its original (CoLA acceptability drop
          <= pairs.MAX_FLUENCY_DROP, the noise sense filter), else 0: the guard that keeps
          `fresh` from rewarding odd words.
The advantage:
    A_i = (R_i - mean(R)) / (std(R) + eps)
The loss raises the log-probability of rewrites better than their group and lowers the rest:
    L = - mean_i [ A_i * (1/|y_i|) sum_t log pi(y_i,t | x, y_i,<t) ]
Each group is sampled from the current policy and used for one update, so the PPO ratio of
GRPO is 1 and its clipping never acts; there is no KL term to a reference model (as in
Dr. GRPO / DAPO), which also keeps a single copy of the model on an 8 GB GPU. The learning rate
is small and the run short, and the adapter kept is the one with the best mean greedy reward
on a fixed set of validation sections.

Optimizer (as experiments/failed/human_dpo.py and the small-batch SFT runs): each update is a
few groups, so Adafactor with a fixed learning rate (no first moment, factored second moment;
--optimizer adafactor, the default), or AdamW with beta2 rescaled from the batch size it was
tuned for to this one: beta2 ** (1 / --beta2-batch).

Inputs: explicit Genius sections (radio_ready.explicit) of the train split (by artist, as the
pairs), at most MAX_LINES lines, never a reserved (commercial evaluation) or evaluation
section, and not a section of the lyric pairs (pairs/final), so the run sees new lyrics.
Validation: VAL_SECTIONS sections of the val split, chosen the same way.

Output: outputs/sft_models/<name>/ in the SFT layout (lora.pt, config.json, train_log.jsonl),
so `radio_ready.train predict --adapter <name>` runs it.

Run:  python -m radio_ready.grpo --adapter abl_combined_ctrl --name grpo_combined_ctrl
      [--steps 300] [--group 6] [--prompts 2] [--lr 1e-5] [--fresh 1 --fluent 1]
      [--optimizer adafactor|adamw] [--beta1 0.9 --beta2 0.999 --beta2-batch 16]
Smoke test: --steps 3 --val 4
"""

import argparse
import json
import re
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from radio_ready import paths
from radio_ready.dpo import adapter_config, changed, prompt_for, reward_parts, total
from radio_ready.train import (IGNORE, MODELS_DIR, collate, load_model, parse_completion,
                               trained_state)

MAX_LINES = 12
VAL_SECTIONS = 32
REPEAT_WINDOW = 300  # rewrites the model's own repeated replacements are counted over
REPEAT_SHARE = 0.10  # a new word in this share of recent rewrites gets the full repeat penalty
EPS = 1e-4


def sections(split: str, n: int, seed: int, detector) -> list[dict]:
    from radio_ready.commercial import reserved_ids
    from radio_ready.eval_set import EVAL_SECTIONS_JSONL
    from radio_ready.labels import artist_split

    skip = reserved_ids() | {json.loads(l)["id"] for l in open(EVAL_SECTIONS_JSONL,
                                                                encoding="utf-8") if l.strip()}
    skip |= {json.loads(l)["id"] for l in open(paths.ROOT / "pairs" / "final.patch.jsonl",
                                               encoding="utf-8")}
    found = []
    for line in open(paths.GENIUS_SECTIONS_JSONL, encoding="utf-8"):
        r = json.loads(line)
        if (r["id"] in skip or not 2 <= len(r["lines"]) <= MAX_LINES
                or artist_split(r["artist"]) != split or not detector.find("\n".join(r["lines"]))):
            continue
        found.append({"id": r["id"], "original": r["lines"]})
    random.Random(seed).shuffle(found)
    return found[:n]


def fitted_weights(path) -> tuple[dict, float, float]:
    """(dpo weights, fresh, fluent) from radio_ready.reward_fit. Among vetted proposals almost
    every line is clean and similar (they passed the filters), so the fit cannot weigh clean
    against the rest: clean and keep keep their hand weights (radio_ready.dpo), and the fitted
    sim, syl, rhyme, fresh and fluent are scaled so that sim + syl + rhyme sum to the hand 3."""
    from radio_ready.dpo import WEIGHTS

    w = json.loads(open(path, encoding="utf-8").read())["weights"]
    scale = sum(WEIGHTS[k] for k in ("sim", "syl", "rhyme")) / sum(w[k] for k in ("sim", "syl", "rhyme"))
    weights = dict(WEIGHTS, **{k: round(w[k] * scale, 4) for k in ("sim", "syl", "rhyme")})
    return weights, round(w["fresh"] * scale, 4), round(w["fluent"] * scale, 4)


WORD_RE = re.compile(r"[a-z0-9'*]+")
RESPELL_MIN = 0.8  # character similarity at or above this, but not exact: the same word respelled


def _plain(w: str) -> str:
    return w.replace("'", "")


def _sim(a: str, b: str) -> float:
    import difflib
    return difflib.SequenceMatcher(None, _plain(a), _plain(b)).ratio()


def word_changes(original: str, rewrite: str) -> list[tuple[str, str, float]]:
    """Original words mapped onto new ones: exact matches are checked off, and each remaining
    old word is paired with the most similar new word of the same changed stretch.
    Returns (old, new, character similarity); joined or split words (everytime / every time)
    are compared as one stretch."""
    import difflib

    ow, nw = WORD_RE.findall(original.lower()), WORD_RE.findall(rewrite.lower())
    pairs = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ow, nw, autojunk=False).get_opcodes():
        if op != "replace":
            continue
        old, new = ow[i1:i2], nw[j1:j2]
        if len(old) != len(new):  # joined or split: compare the stretches as written
            whole = _sim("".join(old), "".join(new))
            if whole >= RESPELL_MIN:
                pairs.append((" ".join(old), " ".join(new), whole))
                continue
        for o in old:
            n = max(new, key=lambda x: _sim(o, x))
            pairs.append((o, n, _sim(o, n)))
    return pairs


SHORTEN_MIN = 0.7  # a near spelling that changes the syllable count: until -> 'til, goin' -> going


def new_words(original: str, rewrite: str, detector=None) -> tuple[int, int]:
    """(replaced words, respelled words) of a rewritten line. A changed old word whose new
    counterpart is at least RESPELL_MIN similar in spelling is a respelling (nothin' -> nothing,
    she -> he, shit -> shift). A near spelling (SHORTEN_MIN) that changes the word's syllables
    (until -> 'til) is allowed only when it brings the line closer to the original's syllable
    count and the line ends within one syllable; it is a respelling otherwise. Any near spelling of an explicit word (fkin) is a
    respelling. Added words with no old counterpart are not counted, so padding does not score."""
    from radio_ready.text import syllables

    target, got = syllables(original), syllables(rewrite)
    replaced = respelled = 0
    for old, new, s in word_changes(original, rewrite):
        if s < SHORTEN_MIN:
            replaced += 1
        elif detector is not None and detector.find(old):
            respelled += 1  # a masked or near spelling of the explicit word
        elif syllables(old) != syllables(new):
            without = got - (syllables(new) - syllables(old))  # the line without this change
            if abs(got - target) <= 1 and abs(got - target) < abs(without - target):
                continue  # serves the meter (closer, and within one): neither rewrite nor penalty
            respelled += 1
        elif s >= RESPELL_MIN:
            respelled += 1
        else:
            replaced += 1
    return replaced, respelled


class Reward:
    def __init__(self, detector, fresh: float = 0.0, fluent: float = 0.0, weights=None,
                 sim_floor: float | None = None, clean_gate: bool = False,
                 reimagine: float = 0.0, tox_drop: float = 0.0, dialect: float = 0.0,
                 form_gate: bool = False, gates: bool = False, repeat: float = 0.0):
        from collections import Counter, deque

        from radio_ready.scoring import Fluency, Similarity, Toxicity

        self.detector, self.sim, self.tox = detector, Similarity(), Toxicity()
        self.fresh_w, self.fluent_w, self.sim_floor = fresh, fluent, sim_floor
        self.clean_gate, self.reimagine_w = clean_gate, reimagine
        self.tox_drop_w, self.dialect_w, self.form_gate = tox_drop, dialect, form_gate
        from radio_ready.dpo import WEIGHTS
        self.weights = weights or WEIGHTS
        self.flu = Fluency() if fluent else None
        self.gates, self.repeat_w = gates, repeat
        self.recent, self.recent_counts = deque(), Counter()  # the model's own recent new words

    def gate(self, original: list[str], lines: list[str]) -> str | None:
        """Why the rewrite fails a hard rule, or None: a made-up word, or a line cut by more than half."""
        from radio_ready import free

        for a, b in changed(original, lines):
            if free.non_words(b, a):
                return "nonword"
            if len(b.split()) * 2 < len(a.split()):
                return "cut"
        return None

    def new_content(self, original: list[str], lines: list[str]) -> list[str]:
        out = []
        for a, b in changed(original, lines):
            if self.detector.find(a):
                out += [n.lower() for o, n, s in word_changes(a, b) if s < 0.7]
        return out

    def repeat_penalty(self, words: list[str]) -> float:
        """Share of the model's recent rewrites using each new word; 10% or more is full penalty."""
        if not words or not self.recent:
            return 0.0
        n = len(self.recent)
        return float(np.mean([min(1.0, self.recent_counts[w] / n / REPEAT_SHARE) for w in words]))

    def remember(self, words: list[str]) -> None:
        self.recent.append(set(words))
        self.recent_counts.update(set(words))
        if len(self.recent) > REPEAT_WINDOW:
            self.recent_counts.subtract(self.recent.popleft())
        if fresh:
            from radio_ready import free
            free.stock_table()  # mined once, cached

    def extra(self, original: list[str], lines: list[str]) -> float:
        from radio_ready import free
        from radio_ready.pairs import MAX_FLUENCY_DROP

        ch = changed(original, lines)
        score = 0.0
        if self.fresh_w:
            spans = [(a, b) for a, b in ch if self.detector.find(a)]
            stock = [bool(free.generic_v3(b, a, self.detector)) for a, b in spans]
            score += self.fresh_w * (1.0 - float(np.mean(stock)) if stock else 1.0)
        spans = [(a, b) for a, b in ch if self.detector.find(a)]
        counts = [new_words(a, b, self.detector) for a, b in spans]
        if self.reimagine_w and counts:  # new content words per changed explicit line, no cap but
            score += self.reimagine_w * float(np.mean(  # each extra word adds less: 1 -> .5,
                [np.log2(1 + c) / 2 for c, _ in counts]))  # 3 -> 1, 7 -> 1.5
        if self.dialect_w and ch:  # any respelling, in any changed line, is not a rewrite
            score -= self.dialect_w * float(np.mean([new_words(a, b, self.detector)[1] > 0 for a, b in ch]))
        if self.tox_drop_w and spans:  # steer toward clean: toxicity of the explicit lines, removed
            before = float(self.tox.score(["\n".join(a for a, _ in spans)])[0])
            after = float(self.tox.score(["\n".join(b for _, b in spans)])[0])
            score += self.tox_drop_w * max(0.0, before - after)
        if self.fluent_w:
            ok = True
            if ch:
                a, b = [x for x, _ in ch], [y for _, y in ch]
                ok = bool((self.flu.score(a) - self.flu.score(b) <= MAX_FLUENCY_DROP).all())
            if self.clean_gate:  # a guard, not a bonus: with reimagining rewarded, nonsense must cost
                self.fluent_ok = ok
            else:
                score += self.fluent_w * float(ok)
        return score

    def __call__(self, original: list[str], cands: list[list[str] | None],
                 remember: bool = True) -> list[float]:
        out = [self.score_one(original, lines) for lines in cands]
        if self.repeat_w and remember:  # judged against earlier groups only, then this group joins the window
            for lines in cands:
                if lines is not None:
                    self.remember(self.new_content(original, lines))
        return out

    def score_one(self, original: list[str], lines: list[str] | None) -> float:
        score = self._score(original, lines)
        if lines is None or score <= 0:
            return score
        if self.gates and self.gate(original, lines):
            return 0.0
        if self.repeat_w:
            score -= self.repeat_w * self.repeat_penalty(self.new_content(original, lines))
        return score

    def _score(self, original: list[str], lines: list[str] | None) -> float:
        out = []
        for lines in [lines]:
            if lines is None:
                out.append(total({"valid": False}))
                continue
            ch = changed(original, lines)
            sim = float(self.sim.pairwise(["\n".join(a for a, _ in ch)],
                                          ["\n".join(b for _, b in ch)])[0]) if ch else 1.0
            tox = float(self.tox.score(["\n".join(lines)])[0])
            if self.sim_floor:  # full credit at or above the floor: no pull toward the
                sim = min(1.0, sim / self.sim_floor)  # closest (stock) swap, only against drift
            parts = reward_parts(original, lines, self.detector, sim, tox)
            if self.clean_gate and parts["valid"] and ch:  # syllables within one, as evaluated
                from radio_ready.text import syllables
                parts["syl"] = float(np.mean([abs(syllables(a) - syllables(b)) <= 1 for a, b in ch]))
            if self.clean_gate and not parts["clean"]:
                out.append(0.0)  # an explicit word left: nothing else counts (form can't buy it back)
                continue
            if self.clean_gate and self.sim_floor:  # meaning drift scales the whole reward down:
                factor, parts["sim"] = parts["sim"], 1.0  # syllables and rhyme can't buy back an
                self.fluent_ok = True  # unrelated line
                score = total(parts, self.weights) + self.extra(original, lines)
                if self.form_gate:  # meter and rhyme scale the reward: new words can't buy them back
                    factor *= (0.25 + 0.75 * parts["syl"]) * (0.5 + 0.5 * parts["rhyme"])
                out.append(factor * score * (1.0 if self.fluent_ok else 0.5))
                continue
            out.append(total(parts, self.weights) + self.extra(original, lines))
        return out[0]


def token_logps(model, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Log-probability of each completion token, and the completion mask."""
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    logits, labels = logits[:, :-1].float(), batch["labels"][:, 1:]
    mask = labels != IGNORE
    logp = torch.gather(F.log_softmax(logits, -1), 2, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return logp, mask


def token_mean_logps(model, batch: dict) -> torch.Tensor:
    """Mean log-probability of the completion tokens of each row."""
    logp, mask = token_logps(model, batch)
    return (logp * mask).sum(-1) / mask.sum(-1).clamp(min=1)


class Reference:
    """The starting (SFT) LoRA weights, swapped in to score tokens for the KL penalty."""

    def __init__(self, params: list):
        self.params = params
        self.ref = [p.detach().clone() for p in params]

    @torch.no_grad()
    def logps(self, model, batch: dict) -> torch.Tensor:
        now = [p.detach().clone() for p in self.params]
        for p, r in zip(self.params, self.ref):
            p.copy_(r)
        logp, _ = token_logps(model, batch)
        for p, c in zip(self.params, now):
            p.copy_(c)
        return logp


@torch.no_grad()
def generate(model, tok, device, prompts: list[str], n: int, sample: bool, max_new: int,
             temperature: float = 1.0):
    model.eval()
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    kw = dict(do_sample=True, temperature=temperature, top_p=0.95) if sample else dict(do_sample=False)
    gen = model.generate(**enc, max_new_tokens=max_new, num_return_sequences=n, use_cache=True,
                         pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, **kw)
    model.train()
    new = gen[:, enc["input_ids"].shape[1]:]
    texts = tok.batch_decode(new, skip_special_tokens=True)
    ids = []
    for row in new.tolist():  # completion tokens up to and including the first EOS
        cut = row.index(tok.eos_token_id) + 1 if tok.eos_token_id in row else len(row)
        ids.append(row[:cut])
    return texts, ids


def validate(model, tok, device, cfg, val, reward, detector, dump=None) -> float:
    """Mean greedy reward; with `dump` (an open file), also writes each greedy rewrite (private,
    gitignored: it holds lyrics)."""
    scores = []
    for r in val:
        prompt = prompt_for(tok, cfg, r["original"], detector)
        texts, _ = generate(model, tok, device, [prompt], 1, False, 30 * len(r["original"]) + 20)
        lines = parse_completion(texts[0], len(r["original"]))
        scores += reward(r["original"], [lines], remember=False)
        if dump:
            dump.write(json.dumps({"id": r["id"], "reward": round(scores[-1], 3),
                                   "original": r["original"], "lines": lines}) + "\n")
    return float(np.mean(scores))


def main() -> None:
    parser = argparse.ArgumentParser(description="GRPO of an SFT adapter on unlabeled sections.")
    parser.add_argument("--adapter", required=True, help="SFT adapter (outputs/sft_models)")
    parser.add_argument("--name", required=True)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--prompts", type=int, default=2, help="input sections per step")
    parser.add_argument("--group", type=int, default=6, help="samples per section (G)")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--optimizer", choices=["adafactor", "adamw"], default="adafactor")
    parser.add_argument("--beta1", type=float, default=0.9, help="AdamW")
    parser.add_argument("--beta2", type=float, default=0.999, help="AdamW")
    parser.add_argument("--beta2-batch", type=float, default=None,
                        help="AdamW: the batch size --beta2 was tuned for; rescaled to this one")
    parser.add_argument("--fresh", type=float, default=0.0,
                        help="weight of the no-stock-swap term (0 = off)")
    parser.add_argument("--fluent", type=float, default=0.0,
                        help="weight of the fluency guard (0 = off; use it with --fresh)")
    parser.add_argument("--sim-floor", type=float, default=None,
                        help="similarity counts fully at or above this (e.g. 0.7, the ParaDeHate "
                             "threshold) and only falls below it: guards meaning without "
                             "rewarding the closest, stock swap")
    parser.add_argument("--clean-gate", action="store_true",
                        help="reward 0 for any sample with an explicit word left, so syllables and "
                             "rhyme can't outweigh cleaning; with --sim-floor, similarity below the "
                             "floor then scales the whole reward instead of being one term")
    parser.add_argument("--reimagine", type=float, default=0.0,
                        help="weight of new content words per changed explicit line (dialect "
                             "respellings not counted), log2(1 + n) / 2, no cap")
    parser.add_argument("--keep", type=float, default=None,
                        help="weight of leaving lines without an explicit word unchanged "
                             "(default: the hand weight, 0.5)")
    parser.add_argument("--form-gate", action="store_true",
                        help="with --clean-gate: the share of changed lines within one syllable "
                             "scales the reward (0.5 to 1), so new words can't outweigh the meter")
    parser.add_argument("--tox-drop", type=float, default=0.0,
                        help="weight of the toxicity removed from the explicit lines")
    parser.add_argument("--dialect", type=float, default=0.0,
                        help="penalty per changed line that respells a word (nothin -> nothing, fkin): character similarity >= RESPELL_MIN, not exact")
    parser.add_argument("--gates", action="store_true",
                        help="0 reward for a made-up word, or a line cut by more than half")
    parser.add_argument("--repeat", type=float, default=0.0,
                        help="penalty weight for new words the model itself keeps reusing")
    parser.add_argument("--kl", type=float, default=0.0,
                        help="weight of a per-token KL penalty to the starting SFT model (0: none)")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="sampling temperature of the groups (top-p 0.95); higher gives the "
                             "group more varied rewrites to compare")
    parser.add_argument("--weights", default=None,
                        help="reward weights fitted to the verdicts (radio_ready.reward_fit "
                             "output); sets sim, syl, rhyme, fresh and fluent (see fitted_weights)")
    parser.add_argument("--val", type=int, default=VAL_SECTIONS)
    parser.add_argument("--train-n", type=int, default=None,
                        help="probe: train on only this many sections, cycled, and write the greedy "
                             "rewrites of them and of the val sections at every eval")
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from radio_ready.explicit import ExplicitDetector

    detector = ExplicitDetector()
    cfg = adapter_config(args.adapter)
    train_in = sections("train", args.train_n or args.steps * args.prompts, args.seed, detector)
    val = sections("val", args.val, args.seed, detector)
    print(f"inputs: train {len(train_in)}, val {len(val)}", flush=True)
    tok, model, device = load_model(cfg, MODELS_DIR / args.adapter, train=True)
    tok.padding_side = "left"
    weights, fresh, fluent = (fitted_weights(args.weights) if args.weights
                              else (None, args.fresh, args.fluent))
    if args.weights and args.sim_floor:
        from radio_ready.dpo import WEIGHTS
        weights["sim"] = WEIGHTS["sim"]  # a floor, not the fitted linear weight
    reward = Reward(detector, fresh, fluent, weights, args.sim_floor, args.clean_gate,
                    args.reimagine, args.tox_drop, args.dialect, args.form_gate, args.gates,
                    args.repeat)
    if args.keep is not None:
        reward.weights = dict(reward.weights, keep=args.keep)
    print(f"reward weights: {reward.weights}, fresh {fresh}, fluent {fluent}, "
          f"sim floor {args.sim_floor}, clean gate {args.clean_gate}, reimagine {args.reimagine}, tox drop {args.tox_drop}, "
          f"dialect {args.dialect}, "
          f"temperature {args.temperature}", flush=True)

    out = MODELS_DIR / args.name
    out.mkdir(parents=True, exist_ok=True)
    new_cfg = dict(cfg, resume=args.adapter, grpo={k: v for k, v in vars(args).items()
                                                   if k not in ("adapter", "name")},
                   reward={"weights": reward.weights, "fresh": fresh, "fluent": fluent,
                           "sim_floor": args.sim_floor, "clean_gate": args.clean_gate,
                           "reimagine": args.reimagine, "tox_drop": args.tox_drop,
                           "dialect": args.dialect, "form_gate": args.form_gate,
                           "gates": args.gates, "repeat": args.repeat, "kl": args.kl,
                           "temperature": args.temperature})
    (out / "config.json").write_text(json.dumps(new_cfg, indent=2))
    params = [p for p in model.parameters() if p.requires_grad]
    ref = Reference(params) if args.kl else None
    if args.optimizer == "adafactor":
        # fixed learning rate: Adafactor's relative step scales updates by the weights' size,
        # and LoRA's B matrices start at zero, so they would not move
        from transformers.optimization import Adafactor

        optim = Adafactor(params, lr=args.lr, scale_parameter=False, relative_step=False,
                          warmup_init=False, weight_decay=0.0)
    else:
        beta2 = args.beta2 ** (1 / args.beta2_batch) if args.beta2_batch else args.beta2
        optim = torch.optim.AdamW(params, lr=args.lr, betas=(args.beta1, beta2),
                                  weight_decay=0.0)
    log = open(out / "train_log.jsonl", "w", encoding="utf-8")
    dump = open(out / "greedy_step0.jsonl", "w", encoding="utf-8") if args.train_n else None
    best = validate(model, tok, device, cfg, (train_in + val) if dump else val, reward, detector, dump)
    if dump:
        dump.close()
    torch.save(trained_state(model), out / "lora.pt")  # the SFT weights, if nothing improves
    log.write(json.dumps({"step": 0, "val_reward": round(best, 4)}) + "\n")
    print(f"step 0: val greedy reward {best:.4f}", flush=True)
    started = time.time()
    for step in range(1, args.steps + 1):
        first = (step - 1) * args.prompts % len(train_in)  # few-example probes cycle the same ones
        batch = (train_in + train_in)[first: first + args.prompts]
        rewards, used, losses, newc, kls = [], 0, [], [], []
        for r in batch:
            prompt = prompt_for(tok, cfg, r["original"], detector)
            texts, ids = generate(model, tok, device, [prompt], args.group, True,
                                  30 * len(r["original"]) + 20, args.temperature)
            rs = np.array(reward(r["original"], [parse_completion(t, len(r["original"]))
                                                 for t in texts]))
            rewards += rs.tolist()
            if args.train_n:  # probe: how far do the samples move from one-word swaps?
                parsed = [parse_completion(t, len(r["original"])) for t in texts]
                counts = [new_words(a, b)[0] for lines in parsed if lines
                          for a, b in zip(r["original"], lines) if a != b and detector.find(a)]
                newc.append(float(np.mean(counts)) if counts else 0.0)
            if rs.std() < 1e-6:
                continue  # every sample alike: no signal from this group
            adv = (rs - rs.mean()) / (rs.std() + EPS)
            src = tok(prompt, add_special_tokens=False)["input_ids"]
            for a, y in zip(adv, ids):
                ex = {"input_ids": src + y, "labels": [IGNORE] * len(src) + y}
                b = collate([ex], tok.pad_token_id, device)
                logp, mask = token_logps(model, b)
                lp = (logp * mask).sum() / mask.sum().clamp(min=1)
                loss = -float(a) * lp / (args.group * len(batch))
                if args.kl:  # k3 estimate of KL(policy || SFT) per token (Schulman), mean over the rewrite
                    diff = (ref.logps(model, b) - logp)[mask]
                    kl = (torch.exp(diff) - diff - 1).mean()
                    loss = loss + args.kl * kl / (args.group * len(batch))
                    kls.append(kl.item())
                loss.backward()
                losses.append(loss.item())
            used += 1
        if used:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optim.step()
        optim.zero_grad(set_to_none=True)
        entry = {"step": step, "reward": round(float(np.mean(rewards)), 4), "groups_used": used,
                 "loss": round(float(np.sum(losses)), 4) if losses else None}
        if kls:
            entry["kl"] = round(float(np.mean(kls)), 4)
        if newc:
            entry["sample_new_words"] = round(float(np.mean(newc)), 2)
        if step % args.eval_every == 0 or step == args.steps:
            dump = open(out / f"greedy_step{step}.jsonl", "w", encoding="utf-8") if args.train_n else None
            entry["val_reward"] = round(validate(model, tok, device, cfg,
                                                 (train_in + val) if dump else val, reward,
                                                 detector, dump), 4)
            if dump:
                dump.close()
            if entry["val_reward"] > best:
                best = entry["val_reward"]
                torch.save(trained_state(model), out / "lora.pt")
            print(f"step {step}/{args.steps}: train reward {entry['reward']:.3f} | val greedy "
                  f"reward {entry['val_reward']:.4f} (best {best:.4f}) "
                  f"({(time.time() - started) / 60:.1f} min)", flush=True)
        log.write(json.dumps(entry) + "\n")
        log.flush()
    new_cfg.update({"steps": args.steps, "best_val_reward": best,
                    "minutes": round((time.time() - started) / 60, 1)})
    (out / "config.json").write_text(json.dumps(new_cfg, indent=2))
    print(f"best val greedy reward {best:.4f}; adapter: {out}")


if __name__ == "__main__":
    main()
