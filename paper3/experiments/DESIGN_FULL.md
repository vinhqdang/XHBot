# Design of the full run (fixed before the run; changes after the pilot are marked)

Data, networks, split, payload, escaped payload, cover actions and training protocol are those of `DESIGN.md`.
Seeds 1000 to 1009, none used before. Seeds change the split, the initial weights and the draws of the attacker; the
accounts are the same, so intervals describe this variation and not other operations.

## Changes after the pilot
1. **Main outcome:** escaped payload with the threshold set again on genuine validation accounts in the changed networks
   (`recal5`, 5% false positives). The fixed threshold and 1% are secondary.
2. **Training on hiding accounts, tested on strategies it has not seen.** Six copies: `random`, `mid`, `shadow`, two each,
   c drawn from {0.5, 1, 2}. The `mid` range is scaled by the share of genuine accounts that lie in the training part.
   - `aug_all`: all six copies.
   - `aug_no_random`, `aug_no_mid`, `aug_no_shadow`: the four copies without that strategy.
3. **Published defence:** `adv`, the adversarial graph learning of BotVA (IJCAI 2026, Section 4.3) on the `multi` network.
   A two-layer generator scores pairs of a training operation account and a genuine training account two steps away,
   the top k are kept with Gumbel-sigmoid weights (straight-through), one-way into the operation account, both ways for the
   10% with the highest degree. The detector minimises loss(G) + 0.5 loss(G'); the generator maximises loss(G'); they
   alternate. The paper does not report k. k is chosen from {8, 32, 128} on pilot seeds 900 to 902 by the lowest mean
   escaped payload (`recal5`) over the cover attacks, which favours `adv`. Not reproduced: feature augmentation for class
   imbalance, text features, the attention network. It is called a reimplementation of the component, not BotVA.
4. **Smarter attacker:** `target` copies the retweets of genuine accounts that the clean `multi` detector finds least suspicious
   (order of its score among genuine accounts, a random start among the lowest 10% for each attacker). It knows the detector.
   It is never used in training.
5. **Same budget for every account:** `flat` is `shadow` with ceil(2 mean(n)) extra retweets for each attacker. In the pilot the
   budget grew with the payload, which alone could make heavy accounts escape more.
6. **Part of the operation:** `shadow` 2 with a random 25% or 50% of the attackers hiding (`part25`, `part50`).
7. `shadow` 4, above every training strength.

Attacks: clean; `random`, `mid`, `shadow`, `target` at 0.5, 1, 2; `shadow` 4; `flat` 2; `part25`, `part50`; `drop` 0.5; `edge` 0.5, 1, 2.
Detectors: `mlp`, `sage_rt`, `sage_crt`, `multi`, `aug_all`, `aug_no_random`, `aug_no_mid`, `aug_no_shadow`, `adv`, `sim`.

## Hypotheses (per population; paired differences over ten seeds, 95% t interval)
- **H1** Hiding works: escaped payload of `multi` rises by at least 15 points from clean to `shadow` 2, and the lower limit is above 0.
- **H2** Counting accounts understates the content: under `shadow` 2, escaped payload of `multi` exceeds the share of accounts
  missed (accounts with payload) by at least 5 points, lower limit above 0. If it fails under `flat`, the text must say that the
  gap comes from heavy accounts hiding more.
- **H3** Training transfers: `aug_no_shadow` removes at least half of the rise of H1.
- **H4** `aug_all` against `adv` under `shadow` 2: no direction is predicted; the difference and its interval are reported.
- **H5** Direct tie editing misjudges the threat: `edge` 2 differs from `shadow` 2 by at least 10 points for `multi`, interval without 0.
A hypothesis counts as supported only if it holds in both populations. Failures are reported in the paper.
Genuine accounts and retweets flagged are reported for every detector, clean cost of each defence included.

## Choice of k for `adv` (made before the full run)
Mean escaped payload (`recal5`) over the cover attacks, seeds 900 to 902: Honduras 12.9 / 11.9 / 16.2 and UAE 20.1 / 17.4 / 16.9
for k = 8 / 32 / 128. Mean of both: 16.5 / 14.7 / 16.6, so k = 32. UAE alone would give 128, by half a point.

## Correction of `adv` (a code review found it; no result of the full run had been read)
Two errors made the generator too weak, which would have favoured `aug_*` in H4.
- Only selected ties passed a gradient to the generator. Now all candidates do; the forward pass is unchanged.
- Accounts with fewer than k genuine accounts two steps away were filled with random ones up to exactly k, so nothing was left
  to choose. Candidates are now filled up to 256 with random genuine training accounts. BotVA uses two-step neighbours only.
The choice of k above used the faulty code and is void. k is chosen again by the same rule, seeds 900 to 902, and `adv` is run separately
from the other detectors, which do not depend on it.

Second choice of k, same rule: Honduras 16.2 / 15.6 / 16.6 and UAE 24.5 / 24.1 / 21.8 for k = 8 / 32 / 128, so k = 128.

## Outcome of the full run (seeds 1000 to 1009; `records/full_*`)
Escaped payload in %, `recal5`; differences in points with 95% intervals.

| | Honduras | UAE | supported |
|---|---|---|---|
| H1 `multi`, `shadow` 2 minus clean | 35.0 [29.2, 40.8] | 63.8 [59.5, 68.2] | yes |
| H2 escaped payload minus accounts missed | 16.0 [11.6, 20.4] | 37.2 [33.7, 40.7] | yes |
| same under `flat` 2 | 2.3 [-1.4, 5.9] | 4.3 [2.4, 6.1] | below 5 points in both |
| H3 share of the rise removed by `aug_no_shadow` | 0.58 | 0.98 | yes |
| H4 `aug_all` minus `adv`, `shadow` 2 | -13.1 [-18.9, -7.3] | -42.6 [-46.8, -38.5] | no direction was predicted |
| H5 `multi`, `edge` 2 minus `shadow` 2 | -5.2 [-10.8, 0.4] | -31.1 [-40.4, -21.8] | no, UAE only |

- H2 comes mainly from heavy accounts hiding more: with the same budget for every account most of the gap is gone.
- `aug_all` costs 4.5 points of escaped payload on clean Honduras data (3.4 to 7.9), nothing in UAE.
- At 1% false positives (`recal1`) `aug_all` still lets 29.4% (Honduras) and 45.0% (UAE) escape under `shadow` 2.
- `adv` learns direct ties and `aug_*` learns changed behaviour, so H4 also compares what they were trained on. Under `edge` 2 in UAE
  `adv` leaves 0.0% and `aug_all` 0.7%; in Honduras 31.5% and 21.2%.
- The strategies left out in training are of the same family (added retweets), so H3 does not show transfer to other behaviour.
- With the fixed threshold hiding makes `multi` flag 38.7% of genuine accounts in Honduras (5.3% clean) but 6.2% in UAE.

# Comparison with methods published in 2026 (written before any of them was run on these data)

This extension was added after the outcome above was known, so the seeds, attacks and measures are not chosen blind; they are kept
exactly as they were. Nothing below was changed after seeing results unless a dated note says so.

## Which methods
Included if (1) published or posted in 2026; (2) the input exists here: ties, times and public profile fields, no text; (3) the paper gives
enough detail to write the method; (4) one method per mechanism. All are reimplementations from the papers.

| Name | Paper | Mechanism |
|---|---|---|
| `mps` | MPS-Bot, WWW 2026, 10.1145/3774904.3792485 | messages over triangles, attention over networks |
| `rem` | ReMiBot, IEEE TCSS 2026, 10.1109/TCSS.2026.3748954 | learned tie reliability, clean and mismatch branches |
| `otp` | OTPCL, KDD 2026, 10.1145/3770855.3818069 | contrastive loss, optimal-transport pseudo-labels, removal of cross-class ties |
| `tam` | Iannucci et al., ICWSM 2026, 10.1609/icwsm.v20i1.42682 | time-aware collaboration weights, multiplex communities |
| `nul` | Silva et al., arXiv 2610.17533 (preprint) | null model for activity and popularity, products of p-values |
| `adv` | BotVA, IJCAI 2026 (already run) | adversarial ties |

Left out: CSC (CIKM 2026) and Ariyarathne et al. (WebSci 2026) need text or full action sequences; HEDGE (TIFS 2026) has a reliability gate, the
mechanism of `rem`; TS-AGA is dated 2027; Iannucci et al. arXiv 2610.37970 is by the authors of `tam` and is a preprint without a rule for single accounts.

## How they are run
- Same split, labels, five networks, attacks and thresholds as the other detectors. Graph detectors are trained on clean data and applied
  to the changed networks. `tam` and `nul` have no training; they are computed again on the changed records.
- `mps`: equations (3) to (9), (11). The triangle step is linear, so it is computed exactly as (I + D^-1 T)/3 with T_ij the number of triangles
  that contain i and j and D_i the number of triangles at i. Accounts without a triangle use a linear map of their own features.
- `rem`: the dual-branch model of paper 2 (equations (3) to (18)). In training at most 15 ties per account and network are drawn at each epoch; scoring uses all.
- `otp`: the five-network model `multi` as backbone, two stages. The first stage gives pseudo-labels on the network being scored, which is purified
  before the second stage scores it. Regularisation and cut-off are chosen on validation accounts as in the paper.
- `tam`: five action types (retweeted tweet, retweeted account, hashtag, mention, reply), equation (2), decay chosen per type by modularity on clean data,
  Leiden on the multiplex. The paper returns groups. The score of an account is the share of operation accounts among the training accounts in its group
  (one prior genuine and one prior operation account, weighted by class share), ties broken by its weight inside the group. This use of labels is ours and favours `tam`.
- `nul`: retweeted tweets and hashtags of original tweets (URLs are not in our record tables), TF-IDF cosine, null distributions by activity,
  p = (1+b)/(1+B), product over indicators and partners. Activities are grouped in logarithmic bins.
- Items used by more than 100 accounts are dropped in `tam`, as in the five networks; not in `nul`, whose null model handles popularity.
- **Time of a cover retweet:** time of the copied retweet plus a uniform delay of 0 to 24 hours.
- **Settings:** for `mps`, `rem`, `otp` two settings are compared on seeds 900 to 902, those of the paper and those of this study; for `nul` the
  minimum activity (10 as in the paper, or 3) and the account rule (product or degree). The lower mean escaped payload (`recal5`) over
  clean and the cover attacks of the pilot (`random`, `mid`, `shadow`), mean of both populations, is kept. This favours the published methods.
- `mps_aug` and `rem_aug`: the same two models trained with the six hiding copies of `aug_all`.

- **Added after the clean data only, before any attack was scored:** on clean UAE data the account rules of `nul` are at chance (AUC 0.52 and 0.49,
  seed 900): genuine accounts there also share far more than chance. An independent check found the p-values calibrated over all pairs of shuffled data
  (4.7% and 6.0% below 0.05). A third rule, `vote`, is therefore offered in the choice of settings: evidence from training operation partners against
  training genuine partners, as for `tam`. It is ours, uses labels and favours `nul`.

- **Also before any attack was scored:** the paper of `otp` gives no learning rate, width, temperature or loss weights. The two settings compared for
  it are those of this study with contrastive weight 0.5 or 0.1 (temperature 0.5, minimum pseudo-label weight 0.5).

- **Corrections after a code review.** The reviewer scored a few attacks on seeds 900 and 901, so these changes are not blind; seeds 1000 to 1009 were
  not touched. All but the first two are neutral or favour the published methods.
  1. The time of a cover retweet was taken from an arbitrary genuine retweet, a median of 14 hours (Honduras) after the earliest one. It is now
     the earliest genuine retweet of that tweet plus 0 to 24 hours. This makes hiding from `tam` easier than the faulty code did.
  2. `tam_f`, an extra row: the attacker also hides in time and posts within 10 minutes of a random genuine retweet of the tweet.
  3. `otp_s1`, the first stage of `otp` without pseudo-labels and purification, joins the choice of settings, because the second stage loses more under hiding.
  4. The prior in `tam` and `vote` is one account split by class share, so that no evidence gives 0.5; accounts without evidence are ordered at random.
  Known and kept: `rem` is trained on at most 15 ties per account and network but scored on all; averaging sampled draws would lower its clean escaped
  payload in Honduras (5.4% to 1.8%) and leaves `shadow` 2 unchanged (63.5% and 63.6%, seed 900).
- **Settings chosen** (seeds 900 to 902, mean `recal5` escaped payload over the ten conditions of the rule, Honduras | UAE, lower is better;
  written before seeds 1000 to 1009 were run):
  - `mps` 56.0 | 8.8 is kept over `mps_p` 59.8 | 8.8.
  - `otp_s1` 21.5 | 28.4 is kept over `otp_p_s1` 22.9 | 31.1, `otp_p` 38.8 | 75.7 and `otp` 39.5 | 76.3. The first stage alone is not the published
    method, so the full method `otp` is reported next to it.
  - `nul10v` 16.0 | 5.8 is kept over `nul3v` 16.5 | 8.6 and the four variants without labels (60.8 to 83.5 | 82.5 to 95.4). `vote` is an addition of this
    study, so the best variant of the paper itself, `nul10p` 60.8 | 85.4, is reported next to it.
  - `tam` 49.9 | 6.3 has one setting. `tam_f`, the attacker who also hides in time, gives 77.6 | 56.3.
  - `rem_p` 55.9 | 37.0 (mean 46.5) is kept over `rem` 51.5 | 44.0 (mean 47.8). Added before any full run of ReMiBot.
  H6 and H7 use the chosen rows `mps`, `otp_s1`, `nul10v`, `tam` and `rem_p`; H8 uses `mps_aug` and `rem_p_aug`. The rows `otp`, `nul10p` and `tam_f` are descriptive.

## Hypotheses (seeds 1000 to 1009, `recal5`, both populations required)
- **H6** Hiding is not a weakness of our simple model only: for each of `mps`, `rem`, `otp`, `tam`, `nul` escaped payload rises by at least 10 points from clean to
  `shadow` 2, lower limit above 0. Reported method by method.
- **H7** `aug_all` has a lower escaped payload under `shadow` 2 than the best of the six published methods in that population (best by mean, which favours them), interval below 0.
- **H8** Training on hiding accounts helps the published models as well: `mps_aug` and `rem_aug` remove at least half of the rise of `mps` and `rem`.
Clean performance is reported for all, including where a published method is better than ours.

## Outcome of the comparison (seeds 1000 to 1009; `records/full_sota.jsonl.gz`, `sota_summary.txt`)
Escaped payload, `recal5`; differences in points with 95% intervals over ten seeds.

| | Honduras | UAE | supported |
|---|---|---|---|
| H6 `mps`, `shadow` 2 minus clean | 65.7 [61.5, 69.9] | 24.3 [15.9, 32.7] | yes |
| H6 `rem_p` | 50.6 [46.5, 54.7] | 78.0 [74.6, 81.4] | yes |
| H6 `otp_s1` | 32.8 [27.6, 38.0] | 66.2 [59.4, 73.0] | yes |
| H6 `tam` | 70.0 [63.5, 76.4] | 14.5 [11.1, 17.8] | yes |
| H6 `nul10v` | 3.6 [1.9, 5.3] | 12.1 [11.0, 13.2] | no, UAE only |
| H7 `aug_all` minus the best published method, `shadow` 2 (`nul10v` in both) | -5.8 [-10.8, -0.7] | -12.9 [-14.5, -11.3] | yes |
| H8 share of the rise removed by `mps_aug` | 0.68 | 0.94 | yes |
| H8 share of the rise removed by `rem_p_aug` | 0.75 | 0.54 | yes |

- **H7 holds only for `recal5`.** Against the best published method of each threshold: `fpr5` Honduras 1.4 [-7.6, 10.4] (`adv`), UAE -13.6 [-14.9, -12.3];
  `recal1` Honduras 2.2 [-3.4, 7.7] (`nul10v`), UAE -23.3 [-34.8, -11.8] (`mps`); `fpr1` Honduras 3.2 [-2.9, 9.3] (`otp_s1`), UAE **30.1 [20.1, 40.1]** (`tam`):
  there `tam` lets less escape but flags 5.1% of genuine accounts against 1.0%. With both held at 1% (`recal1`) it lets 78.3% escape and `aug_all` 45.0%.
- At the fixed thresholds in Honduras the best rivals also flag more genuine accounts than `aug_all`: `adv` 30.0% against 13.4% (`fpr5`), `otp_s1` 20.1% against 2.7% (`fpr1`).
  `nul10v` under `recal1` has no such cost.
- **H8** holds under `recal5` and `fpr5`. Under `recal1` `mps_aug` removes 0.45 in Honduras and `rem_p_aug` 0.18 in UAE; under `fpr1` `rem_p_aug` removes 0.18 in UAE.
- `mps_aug` is level with `aug_all` in UAE (-0.1 [-1.2, 1.1]) and better at 1% false positives (`aug_all` minus `mps_aug` 19.3 [11.5, 27.2] under `recal1`).
- The closest rival `nul10v` uses training labels, an addition of this study. The best variant of the paper itself (`nul10p`) lets 26.1% escape on clean data in
  Honduras and most of the content in UAE.
- `tam` depends on posting times: when the attacker also hides in time (`tam_f`) escaped payload rises by 82.6 and 83.6 points.
