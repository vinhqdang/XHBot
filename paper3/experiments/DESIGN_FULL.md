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
