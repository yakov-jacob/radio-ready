# Final results (test split, 250 sections by held-out artists)

Run on one NVIDIA L4 (GCP), Dec 15-16, with `experiments/final/run_all.sh` stages and
the evaluation of `radio_ready.evaluate --group test`. Baseline outputs are Jacob's
(`baselines/*.patch.jsonl`) on the same 300 evaluation sections. Training data: the 494
fully approved pairs of `pairs/final.jsonl` (2921091), stage 1 on ParaDeHate (6,098 pairs).

Sorted by Radio-J. Means are over the sections a system has a valid rewrite of (coverage).

| System | coverage | clean | syl_abs_diff | rhyme_kept | similarity | sta | fl | j | radio_j | aae_delta | ref_chrf |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Control SFT + best-of-8 rerank | 1.000 | 0.952 | 0.294 | 0.850 | 0.975 | 0.556 | 0.712 | 0.381 | 0.301 | -0.039 | 69.2 |
| Control SFT | 0.984 | 0.894 | 0.552 | 0.789 | 0.977 | 0.492 | 0.728 | 0.364 | 0.269 | -0.033 | 70.4 |
| Control SFT, no ParaDeHate | 0.976 | 0.836 | 0.538 | 0.804 | 0.981 | 0.488 | 0.743 | 0.354 | 0.264 | -0.030 | 70.7 |
| Control SFT + DPO | 0.996 | 0.823 | 0.386 | 0.840 | 0.981 | 0.478 | 0.717 | 0.337 | 0.261 | -0.027 | 74.0 |
| Plain SFT | 0.964 | 0.846 | 1.347 | 0.803 | 0.980 | 0.490 | 0.735 | 0.362 | 0.252 | -0.027 | 73.6 |
| Plain SFT + DPO | 1.000 | 0.748 | 0.388 | 0.854 | 0.985 | 0.428 | 0.731 | 0.311 | 0.247 | -0.020 | 74.6 |
| BART-detox | 1.000 | 0.884 | 1.469 | 0.807 | 0.978 | 0.560 | 0.752 | 0.414 | 0.199 | -0.055 | 68.1 |
| Qwen-7B free v2 (prompted) | 1.000 | 0.596 | 0.675 | 0.698 | 0.981 | 0.372 | 0.775 | 0.297 | 0.178 | -0.025 | 70.4 |
| Dictionary | 1.000 | 1.000 | 0.474 | 0.832 | 0.987 | 0.476 | 0.579 | 0.263 | 0.174 | -0.035 | 72.1 |
| Qwen-7B lines (prompted) | 1.000 | 0.564 | 0.709 | 0.728 | 0.982 | 0.312 | 0.785 | 0.240 | 0.169 | -0.023 | 70.2 |
| Reverse context | 1.000 | 0.992 | 1.619 | 0.375 | 0.947 | 0.608 | 0.879 | 0.496 | 0.114 | -0.088 | 50.8 |
| Qwen-7B (prompted) | 0.756 | 0.392 | 0.961 | 0.702 | 0.926 | 0.323 | 0.850 | 0.256 | 0.113 | -0.079 | 55.6 |
| Mute | 1.000 | 1.000 | 1.532 | 0.832 | 0.985 | 0.580 | 0.422 | 0.235 | 0.105 | -0.041 | 71.2 |
| Qwen-1.5B untuned | 0.476 | 0.571 | 1.643 | 0.319 | 0.829 | 0.454 | 0.919 | 0.325 | 0.054 | -0.159 | 37.7 |
| Copy (no change) | 1.000 | 0.012 | nan | nan | 1.000 | 0.040 | 1.000 | 0.040 | 0.040 | 0.000 | 70.7 |

Files (no lyrics):
- `summary.csv`: the table above, all metrics
- `scores.csv`: every (section, system) score
- `errors.csv`, `error_counts.csv`: automatic error tags (radio_ready.errors): share of sections
  with each error per system. Meaning drift = a changed line kept under half of its non-explicit
  content words; stock swap = a fixed list of stock substitutes (freak, stuff, dang, heck...)
- `training/`: loss curves and configs of every adapter (stage1, plain_stage2, ctrl_stage2,
  ctrl_no_paradehate, plain_dpo, ctrl_dpo)

DPO: 252 (control) and 272 (plain) training pairs from 8 samples per input; validation
preference accuracy 0.75 (control) and 0.69 (plain) after 2 epochs.

## Human evaluation (blind ranking)

100 test sections; four systems per section, shown as A-D in random order; each annotator
ranked 40 sections (10 shared by all three, 30 their own), 1 = best radio edit; ties allowed
(converted to average ranks). Shared sections count once (mean of the three annotators).

| System | Mean rank (95% bootstrap CI) | Ranked best |
|---|---|---|
| Control SFT | 2.19 (2.03-2.36) | 51% |
| Plain SFT | 2.25 (2.06-2.44) | 52% |
| Control SFT + DPO | 2.37 (2.22-2.54) | 43% |
| Qwen-7B free v2 | 3.18 (2.97-3.38) | 19% |

Head to head (ties count half): every SFT system beats the prompted Qwen-7B (free v2) on
70-74% of sections; Control SFT vs Plain SFT 52%; Control SFT vs Control SFT + DPO 56%.
Agreement on the 10 shared sections: Kendall's W 0.72 (tie-corrected); pairwise Spearman
0.85, 0.47, 0.50. 56% of rows had a tie (identical outputs). Human preference vs Radio-J:
the order agrees on 66.7% of 198 strictly ordered pairs; per-section Spearman 0.35.

Files: `human_eval_results.csv`, `human_eval_head_to_head.csv`, `human_eval_rankings.csv`
(every judgement, no notes), `human_eval_key.csv` (which letter was which system).
