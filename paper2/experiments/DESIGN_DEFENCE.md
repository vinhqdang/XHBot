# Defence: evidence that added ties cannot dilute (written before any run of this model)

Problem. One-way ties added after training cut GraphSAGE recall by 16 to 92 points on five of six relations. A mean is diluted by added neighbours.

Model `mono`. score(u) = f(x_u) + sum_k w_k(x_u) * m_k(u), with w_k >= 0 and m_k(u) = log(1 + sum_{v in N(u)} phi_k(x_v)), phi_k >= 0.
f, w, phi are learned from own attributes only. `mono2` adds a second round: z_v = phi'(x_v) + P m(v), P >= 0, m'(u) = log(1 + sum_v z_v).
Property: every quantity is non-decreasing in the tie set for fixed attributes, so adding any ties, anywhere, by anyone, cannot lower any score.
Cost to be measured: neighbours can no longer exonerate an account, so clean performance may drop, and two-way ties can raise genuine scores (framing).

Baselines: `mlp`; `sage` (mean); `sum` (same as `mono` with signs unconstrained); `max` (elementwise maximum, unconstrained); `sage_aug` (GraphSAGE trained
with one-way ties from random training accounts of both classes to random training genuine accounts, 0 to 4 times degree, redrawn each epoch).

Pilot: the six relations of E5; seeds 100-102 (not used for reported results; the populations are the same, so this is not independent data).
Threshold for every model: 5% false positives on clean validation accounts. Reported: clean macro-F1 (argmax), AUC, recall and false positives clean and under attack.
Attacks on test positives: one-way ties to random genuine accounts (1, 4, 16 x degree); one-way ties to the 10% most genuine-looking accounts by `mlp` (4 x);
two-way random ties (4 x); deletion of all ties to other positive accounts (outside the guarantee).

Go rule: averaged over the six relations, `mono` or `mono2` (i) loses at most 2 points of clean macro-F1 against `sage`, and (ii) has higher recall at 4 x one-way ties than
`sage`, `sage_aug` and `mlp` at the same false-positive setting. If it fails, the paper stays as it is and the failure is reported to the author.

Status note (added while the pilot was running; the go rule above is unchanged). The monotonicity property is not new: it follows from known results on
monotonic graph neural networks (arXiv 2606.17882, 2305.18015), and non-negative models are used against additive evasion of malware detectors
(arXiv 2108.12473, 2611.28825); related statements exist for fraud (FRAUDAR, 10.1145/2939672.2939747; BadLink, arXiv 1805.10053). Any claim is limited to
the application and its measured cost.

## Outcome of the pilot: the go rule is not met

Mean over the six relations and seeds 100-102, in per cent (`records/defence_pilot.jsonl`):

| model | macro-F1 | recall, clean | recall, 4x one-way | FPR, clean | FPR, 4x two-way | recall, ties cut |
|---|---|---|---|---|---|---|
| `mlp` | 79.4 | 69.9 | 69.9 | 4.6 | 4.6 | 69.9 |
| `sage` | 88.7 | 87.1 | 43.4 | 5.5 | 4.5 | 82.6 |
| `sage_aug` | 87.9 | 86.0 | 75.9 | 5.5 | 6.5 | 80.8 |
| `sum` | 86.8 | 80.9 | 43.0 | 5.5 | 12.1 | 71.5 |
| `max` | 82.9 | 74.4 | 56.8 | 4.9 | 4.5 | 67.7 |
| `mono` | 83.8 | 75.8 | 86.9 | 4.8 | 7.3 | 54.4 |
| `mono2` | 84.3 | 74.3 | 84.1 | 5.0 | 7.8 | 52.2 |

(i) fails: clean macro-F1 against `sage` changes by -4.9 (`mono`) and -4.4 (`mono2`) points; the limit was -2.
(ii) holds on average: both have higher recall at 4x one-way ties than `sage`, `sage_aug` and `mlp`.
`mono` and `mono2` also raise false positives under two-way ties and lose more recall when ties are deleted.
Decision: no full run of `mono` or `mono2`, and the paper is not rewritten around them.

# Second design (written after the pilot above and before any run of the models below)

Considered and dropped without a run: aggregating only ties that an account cannot create itself (incoming ties). In Honduras `retweet` 1% of positive
accounts have an incoming tie against 96% with an outgoing one, so the usable evidence lies in ties the attacker controls.

What the pilot suggests: accumulation resists dilution, the mean gives clean accuracy, and training with one-way ties recovers most of the loss except in
Honduras `retweet`. Model `both`: GraphSAGE whose neighbour input in each layer is the mean and, beside it, log(1 + sum of non-negative neighbour
features), with unconstrained weights. `both_aug`: the same model trained with the one-way ties of `sage_aug`. There is no guarantee. The parts are known
(several aggregators in one layer: Corso et al. 2020, arXiv 2004.05718; training with perturbed graphs), so the question is empirical.

Pilot: same relations, seeds 100-102, attacks and threshold; `both` is the ablation. These seeds suggested the design, so they only decide whether to go on.
Go rule for `both_aug`, on the mean over the six relations: (i) clean macro-F1 at most 2 points below `sage`; (ii) recall at 4x one-way ties higher than
`sage_aug` and `mlp`; (iii) recall under `hard4` and 16x not lower than `sage_aug`.
Full run in either case: `mlp`, `sage`, `sage_aug`, and `both`, `both_aug` if the rule is met, on seeds 200-209, which no earlier run used. The accounts are the same,
so this confirms against new splits and initial weights, not on new populations. All relations and failures are reported.

## Outcome of the second pilot: the go rule is narrowly not met

Mean over six relations and seeds 100-102, in per cent (`records/defence_pilot2.jsonl`; the other models are in `records/defence_pilot.jsonl`):

| model | macro-F1 | recall, clean | 4x one-way | 16x one-way | `hard4` | FPR, 4x two-way |
|---|---|---|---|---|---|---|
| `mlp` | 79.4 | 69.9 | 69.9 | 69.9 | 69.9 | 4.6 |
| `sage` | 88.7 | 87.1 | 43.4 | 27.8 | 28.9 | 4.5 |
| `sage_aug` | 87.9 | 86.0 | 75.9 | 64.4 | 71.4 | 6.5 |
| `both` | 89.2 | 87.1 | 52.9 | 35.6 | 45.9 | 4.5 |
| `both_aug` | 88.4 | 87.3 | 81.4 | 75.6 | 71.4 | 8.2 |

(i) holds (-0.3 points). (ii) holds (+5.5 over `sage_aug`). (iii) holds at 16x (+11.2) and fails under `hard4` by 0.016 points, which is a tie in practice but not
"not lower". More important, the gain at 4x comes from one relation: Honduras `retweet` (+39 points, positive on all three seeds). Without it the mean difference to
`sage_aug` is -1.2 at 4x and -7.2 under `hard4`. In Honduras `co_retweet` two-way ties raise the false positives of `both_aug` to 20.8.
Decision: `both` and `both_aug` are not part of the full confirmatory run. The run of `mlp`, `sage` and `sage_aug` on seeds 200-209 has started.

## Outcome of the full run (seeds 200-209, 180 records, `records/defence_full.jsonl`)

Mean over the six relations, in per cent:

| model | macro-F1 | recall, clean | 1x one-way | 4x one-way | 16x one-way | `hard4` | 4x two-way | ties cut | FPR, clean | FPR, 4x two-way |
|---|---|---|---|---|---|---|---|---|---|---|
| `mlp` | 80.0 | 71.3 | 71.3 | 71.3 | 71.3 | 71.3 | 71.3 | 71.3 | 5.4 | 5.4 |
| `sage` | 89.3 | 87.1 | 66.1 | 42.5 | 27.5 | 23.7 | 66.5 | 82.4 | 5.0 | 4.6 |
| `sage_aug` | 88.7 | 86.4 | 79.6 | 75.7 | 63.5 | 70.0 | 81.8 | 80.2 | 5.0 | 5.9 |

Recall at 4x one-way ties, mean (SD over seeds):

| relation | `mlp` | `sage` | `sage_aug` |
|---|---|---|---|
| Honduras co-retweet | 68.0 (7.4) | 3.1 (1.4) | 72.8 (3.0) |
| Honduras retweet | 68.0 (7.4) | 0.1 (0.3) | 31.4 (24.1) |
| MGTAB following | 79.0 (3.3) | 50.0 (4.1) | 74.5 (3.2) |
| MGTAB shared hashtag | 79.0 (3.3) | 83.9 (2.0) | 82.0 (2.1) |
| UAE co-retweet | 67.0 (2.6) | 56.0 (16.9) | 95.9 (2.5) |
| UAE retweet | 67.0 (2.6) | 62.1 (13.5) | 97.6 (1.2) |

- Training with one-way ties raises recall at 4x by 33.2 points on average (all ten seeds) at a cost of 0.7 points of macro-F1. The cost is concentrated in
  Honduras co-retweet: -2.6 points of macro-F1 and -6.9 of clean recall.
- At 4x, `sage_aug` beats `mlp` on four relations, by 3.0 to 30.6 points, and loses on two: Honduras retweet (-36.5) and MGTAB following (-4.4).
- At 16x, outside the range of 0 to 4 used in training, the average falls below `mlp` (63.5 against 71.3). `sage_aug` is below `mlp` on three relations: both Honduras
  relations (-47.8 co-retweet, -44.6 retweet) and MGTAB following (-4.1).
- Under `hard4` it equals `mlp` on average (70.0 against 71.3) and again fails on Honduras retweet (18.4 against 68.0).
- Two-way ties raise its false positives from 5.0 to 5.9 on average, and to 7.8 in Honduras co-retweet.

Limits. The seeds are new splits and initial weights of the same accounts, so the runs are not independent samples of accounts and any p-value over seeds is descriptive.
The attack at 1x and 4x has the same form as the training perturbation, which favours `sage_aug`. The attacker does not adapt to the defence.

## Exploratory addition (written before the run)

`both` and `both_aug` missed their go rule, so they were not part of the confirmatory run. They are now run on the same seeds 200-209 as an exploratory analysis with one
question: does the gain on Honduras retweet (4x one-way: 74.8 against 35.7 for `sage_aug` in the pilot) repeat? The pilot result, including the missed rule, is reported beside it, and all six
relations are reported whatever the outcome. The decision to run them was taken after the results of the full run above were known.

## Outcome of the exploratory addition (seeds 200-209, 120 records, `records/defence_explore.jsonl`)

Recall at 4x and 16x one-way ties and under `hard4`, mean over ten seeds:

| relation | 4x `sage_aug` | 4x `both` | 4x `both_aug` | 16x `sage_aug` | 16x `both_aug` | `hard4` `sage_aug` | `hard4` `both_aug` |
|---|---|---|---|---|---|---|---|
| Honduras co-retweet | 72.8 | 68.8 | 80.0 | 20.2 | 78.7 | 69.9 | 79.5 |
| Honduras retweet | 31.4 | 0.9 | 30.1 | 23.4 | 8.6 | 18.4 | 29.9 |
| MGTAB following | 74.5 | 24.0 | 70.6 | 74.9 | 52.3 | 75.5 | 77.3 |
| MGTAB shared hashtag | 82.0 | 76.1 | 78.1 | 82.4 | 79.9 | 83.6 | 52.8 |
| UAE co-retweet | 95.9 | 87.0 | 80.3 | 82.6 | 79.2 | 96.0 | 79.0 |
| UAE retweet | 97.6 | 62.2 | 95.7 | 97.5 | 82.0 | 76.5 | 88.7 |
| mean | 75.7 | 53.2 | 72.5 | 63.5 | 63.5 | 70.0 | 67.9 |

Answer: no. The gain on Honduras retweet does not repeat (30.1 against 31.4; pilot 74.8 against 35.7). On average `both_aug` is no better than `sage_aug`. In UAE co-retweet it
collapses on two of ten seeds (203: 12, 204: 0 at 4x) with normal macro-F1 on the original network. Its one large and consistent advantage is Honduras co-retweet at 16x.
