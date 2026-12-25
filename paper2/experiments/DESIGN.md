# Experiment design (fixed before the full runs)

A three-seed pilot on five MGTAB relations preceded this file (GCN below MLP on all
five; ego-separated aggregation roughly level with MLP). Everything below was fixed
after that pilot and before any full run. Results that contradict the hypotheses are reported.

## Data schema (one .npz per population)
`X` float32 [n,d]; `y` int {0,1} (1 = automated / operation account); `edge_index` int64 [2,m];
`edge_type` int [m]; `rel_names` str [R]. Optional `amp` int [n] (retweets issued by the account).
Populations: MGTAB (7 relations), Honduras and UAE information operations (5 layers).

## Protocol
Split 70/20/10, stratified, per seed. Features standardised on training nodes, clipped to [-5,5].
Two layers, hidden 64, dropout 0.5, Adam lr 0.01, wd 5e-4, class-weighted cross-entropy, 200 epochs,
evaluated every 5, checkpoint by validation macro-F1. Same settings for every model, no per-model tuning.
Seeds 0-9 (edge-gated models 0-4). Edges symmetrised and de-duplicated except in `dir`.
Metrics: macro-F1, balanced accuracy, average precision on test. Comparisons are paired by seed.

## Models
- `mlp`   attributes only.
- `gcn`   mean over neighbours and self (the operator analysed by the theory).
- `sage`  own representation concatenated with neighbour mean (no self loop).
- `dir`   as `sage`, with separate means over in- and out-neighbours (after directional R-GCN, 2026).
- `csna`  cost-sensitive aggregation of Weiss (2026), lite variant.
- `relgate` reliability gate with clean and mismatch branches (after ReMiBot, 2026; from its published description).
- `oracle` `gcn` with all cross-class edges removed using the true labels. Upper bound only, never a detector.

## E1 Does the criterion predict trained outcomes?
Unit: (population, relation). Outcome: seed-mean F1(model) - F1(mlp), for `gcn` and `sage`.
Predictors, computed from TRAINING labels only: criterion ratio with measured eta; criterion ratio with
model-implied eta = c*rho; edge homophily; adjusted homophily; label informativeness.
Report sign accuracy (gcn) and Spearman correlation across relations.
H1: the criterion's sign is right for gcn, while edge homophily > 0.5 wrongly signals benefit.

## E2 Do 2026 edge gates reach the pruning quality the theory requires?
theta = mean weight on cross-class edges / mean weight on same-class edges, at automated accounts.
Required theta*: largest theta for which the exact criterion ratio reaches 1. Report achieved theta, theta*, and
edge AUC of the weights. H2: achieved theta > theta* on relations where the gated models do not beat `sage`.

## E3 Relation selection
Ego-separated multi-relational model (one mean per relation + own features): all relations vs top-k by
criterion vs top-k by edge homophily vs top-k by adjusted homophily, k = 1,2,3.

## E4 Amplification removed (Honduras, UAE)
Score test accounts, set the threshold at 1% and 5% false-positive rate on validation genuine accounts, and report
the recall of operation accounts, the share of operation retweets removed, and the share of genuine retweets lost.
The release holds no retweets of operation accounts by genuine accounts, so reach into the genuine audience is
NOT measurable and is not claimed.
Account attributes for these populations are profile fields only: controls were collected by topic, so any
content-mix attribute would encode the collection rule.

## Amendment 1 (after inspecting the Honduras release, before any model was trained on it)
- The shared-URL layer is dropped. The operation file stores expanded URLs and the genuine file stores t.co
  links, so no URL can ever match across classes; the layer would be a perfect artefact.
- Controls are matched on topic. Most genuine Honduras tweets carry #EEUU and never touch the campaign, so
  unmatched controls differ from operation accounts by collection rule. Campaign hashtags are those used at
  least 10 times by operation accounts and at a higher rate per tweet than by genuine accounts. Both classes keep only
  accounts with at least 5 tweets and at least one campaign hashtag. The rule selects on content, so
  the shared-hashtag layer is reported but flagged as partly conditioned on.

## Amendment 2 (after reading the full texts of Fernandes et al. 2026 and ReMiBot, before any full run)
- `relgate` is replaced by three models built from ReMiBot's published equations (3)-(18), at this study's width:
  - `remibot`: full model (relation-calibrated reliability q, clean branch, mismatch branch, gated residual, all losses).
  - `cw`: clean branch only, weighted by learned q with edge supervision (their "confidence weighting").
  - `cw_open`: identical to `cw` with q fixed to 1 and no edge losses. This is the control Fernandes et al. name but
    did not run; `cw` minus `cw_open` isolates the gate from the rest of the architecture.
- E2 therefore reports, per relation: theta and test-test edge AUC for `csna`, `cw`, `remibot`; the gain of `cw` over `cw_open`;
  and the required theta*.
- GCN disagreement. ReMiBot reports GCN 79.79 on MGTAB against 85.28 for self features only; Fernandes et al. report GCN 85.61
  against MLP 84.92 without feature scaling. Diagnostic: `mlp`, `gcn`, `sage` on the union of all relations and on
  following+friendship, with standardised and with raw features.
- Edge homophily is also reported per class, since pooled homophily near 0.93 coexists with rho near 0.97 on `following`.

## Amendment 3 (after reading OTPCL, MPS-Bot and CSC, before any full run)
- `purge`: hard edge deletion in the style of OTPCL's purification step (their eq. 14). An edge is removed when both endpoints
  are confidently predicted and the predictions disagree. Stage one is `sage`; the confidence threshold is the one, among
  {0.6, 0.7, 0.8, 0.9, 0.95}, with the best validation macro-F1 after retraining. Only the edge-removal rule is taken: no optimal
  transport, pseudo-label loss or contrastive loss, so it is reported as "confident-disagreement pruning", not as OTPCL.
  Retrained with both `gcn` and `sage` aggregation. For deletion, theta = share of cross-class edges kept / share of same-class kept.
- Reported GCN macro-F1 on MGTAB differs across 2026 papers: 79.09 (MPS-Bot), 79.79 (ReMiBot), 85.61 (Fernandes et al.).
  MPS-Bot has no structure-free baseline. The scaling and relation-set diagnostic of Amendment 2 addresses this spread.
- MPS-Bot and CSC are cited and tabulated from their papers, not reimplemented.

## Amendment 4 (after reading HEDGE and TS-AGA, before any full run)
- Published MGTAB tables mix bot-class and macro F1 (see `paper2/references/README.md`). Every run therefore reports accuracy,
  macro-F1 and bot-class F1. Numbers from other papers are never ranked against ours; they are listed with their F1 definition.
- GCN is reported at 73.91 to 85.61 macro-F1 on MGTAB across four 2026 papers, a wider range than most claimed improvements.
- HEDGE and TS-AGA are cited and tabulated, not reimplemented. TS-AGA's published retention rates give theta = 0.74 at bots on TwiBot-20.

## Amendment 5 (after reading RoBCtrl, before any full run): E5, why does GraphSAGE resist added camouflage?
RoBCtrl attributes GraphSAGE's robustness to neighbour sampling and does not test it. The theory points to the separate ego term instead.
- 2 x 2 design: ego mixed into the neighbour mean (`gcn`) or kept separate (`sage`), crossed with the full neighbourhood or a sample of
  10 neighbours per node, redrawn at every training epoch and fixed by seed at test time.
- Evasion only: train on the clean graph; at test time each TEST bot gains k new ties to genuine accounts drawn uniformly, with
  k = 0, 0.5, 1, 2, 4 times its degree (at least 1 when k > 0). Models never train on the changed graph, so injected edges cannot teach
  labels; `mlp` must stay exactly flat and is the leakage control named by Fernandes et al.
- Metrics: macro-F1, bot-class F1, bot recall, human false-positive rate. Relations: MGTAB following and hashtag; co-retweet and retweet
  on both information operations. Seeds 0-9.
- Prediction, fixed now: the ego term accounts for more of the retained bot recall than sampling does. If sampling matters more, report it.

## Amendment 6 (POST HOC: written after the MGTAB and Honduras E5 results): one-way injected ties
- What was seen: on the MGTAB hashtag relation, E5 raised GCN's bot recall (72.0 to 96.5 at k = 4, 10 seeds) instead of lowering it.
- Two explanations were tested on 5 seeds and rejected. Degree inflating the signal: the operator is already a neighbourhood mean.
  Random genuine neighbours read as automation: giving the same ties to test humans lowered their bot rate to 0 (`run_random_ties.py`).
- Remaining explanation: E5 ties are symmetric and all test bots are attacked at once, so attacked genuine accounts pass messages
  between bots at the second hop. A flat `mlp` does not detect this, because the leak runs through the changed graph.
- `run_oneway.py` compares the E5 ties with the same ties read by the bot only (the genuine account does not aggregate from the bot).
  Same six relations, seeds 0-9, `gcn` and `sage` with full neighbourhoods. One Honduras retweet seed had been seen before this was written.
- Expectation: one-way recall is at or below symmetric recall. Results are reported for both versions and labelled exploratory.
- Outcome (120 runs, `records/oneway_ties.jsonl`): see the record file; both versions are reported in the paper.

## Amendment 7 (POST HOC: written after all results above, before this analysis was run): the classifier the theorem covers
- The theorem concerns one round of averaging over neighbours only. `gcn` adds the account itself, a second layer and learned maps, and
  `gcn` and `sage` differ in more than the separation of own attributes. `run_inputs.py` removes these differences: the same classifier
  (one linear layer, and the `mlp`) is trained on four fixed inputs: own attributes (`own`); mean over neighbours (`nbr`); mean over the
  account and its neighbours (`mix`); own attributes and neighbour mean side by side (`cat`).
- Training, validation and test use only accounts with at least one tie in the relation, the same accounts for all four inputs, so scores differ from E1.
- Report: sign accuracy of the criterion for `nbr` minus `own`, and `mix`, `cat` minus `own`. All 17 relations, seeds 0-9. Exploratory.
- Also unplanned: the runs without account age (single-relation comparison and amplification count only) and `run_random_ties.py`.
- Outcome (170 runs, `records/fixed_inputs.jsonl`, `analyse_inputs.py`): criterion sign right on 16/17 for `nbr` and `mix`, both classifiers, macro-F1 and balanced
  accuracy (adjusted homophily 13/17 and 11/17); `cat` minus `own` between -3.9 and +8.4 (balanced accuracy).
- Scaling check (`check_inputs_scaling.py`, `records/fixed_inputs_scaled.jsonl`): with the neighbour mean standardised again on training accounts,
  linear classifier, the criterion is right on 16/17 (balanced accuracy) and 15/17 (macro-F1). Always predicting harm is right on 14/17 and 12/17.
