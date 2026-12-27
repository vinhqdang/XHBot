# Design of the pilot (fixed before any result was seen)

## Data
Honduras and UAE operations with genuine accounts (Zenodo, doi:10.5281/zenodo.23318545). Same accounts and
network rules as `paper2/experiments/build_io.py`: retweet, mention, reply, co-retweet, shared hashtag; items with
more than 100 users dropped; each account keeps its 50 strongest co-use partners; the union is kept.
Attributes: the five profile attributes. Activity counts are not used, because the genuine accounts were
sampled with a limit on posts, so counts would reveal how the data were collected.

## Split and threshold
50/20/30 train/validation/test, stratified. Networks contain all accounts; training operation accounts act as
the part of the operation already known. The threshold is set on genuine validation accounts in the unchanged
networks at 5% (main) and 1% false positives, and stays fixed under attack.

## Payload and outcome
Payload: distinct (operation account, retweeted tweet) pairs in the real data, for test operation accounts.
Main outcome, **escaped payload**: payload pairs still issued by unflagged test accounts, divided by the
original payload. Dropped pairs count as not escaped.
Also: accounts missed; pushed tweets that keep at least one unflagged test amplifier; genuine accounts and genuine
retweets flagged; ties delivered per extra retweet.

## Actions (test operation accounts with payload, all taking part)
For account i with payload n_i:
- `random` c: ceil(c n_i) extra retweets drawn from genuine (account, tweet) pairs, so popular tweets more often.
- `mid` c: the same number, uniform over tweets with 10 to 90 genuine retweeters.
- `shadow` c: the account copies the retweets of one random genuine account, then of the next, until the number is
  reached. Repeated overlap gives a strong tie that can survive the 50-partner rule.
- `drop` d: a random share d of the payload is not issued.
c in {0.5, 1, 2}; d in {0.25, 0.5, 0.75}. Extra retweets skip tweets the account already retweeted.
An extra retweet also carries the author, hashtags and mentions of the tweet, as real retweets do. All five networks
are rebuilt from the changed records.
- `edge`: comparison with the usual attack. For each c, the co-retweet and retweet networks of the unchanged data get
  ceil(c n_i) one-way ties per account directly from random genuine accounts.

## Detectors
`mlp` (profile only); `sage_rt`, `sage_crt` (GraphSAGE on one network); `multi` (GraphSAGE with separate means for the
five networks); `multi_aug` (`multi` trained also on networks where a random half of training operation accounts add
extra retweets, four pre-built copies, strategies and c drawn at random); `sim` (no training: mean of the ten
largest TF-IDF cosine similarities between retweeted-tweet lists, the usual coordination score).
Training protocol of paper 2: width 64, dropout 0.5, Adam 0.01, weight decay 5e-4, class weights, 200 epochs, best validation
macro-F1.

## Seeds
Pilot: 900, 901, 902. The full run uses other seeds.

## What the pilot decides
- D1: without attack, the best network detector lets at least 10 points less payload escape than `mlp` in both
  populations. Otherwise there is nothing to lose and the question fails.
- D2: one of (a) some action strategy with c <= 2 raises escaped payload of the best network detector by at least 15
  points in both populations; or (b) `edge` raises it by at least 15 points and the best action strategy by less than
  half as much, so that direct tie editing overstates the threat. Between the two the result is weak and the design is
  changed or dropped.
- D3: whether escaped payload and accounts missed differ by at least 10 points anywhere. Otherwise counting content adds
  nothing over counting accounts and the claim must be dropped.
All results are reported to the author before the full run.

## Corrections before the pilot results were read as a whole
One trial run (seed 900) had been seen when these were made. No threshold or decision rule was changed.
- `edge` is capped at the number of genuine accounts (a few Honduras accounts exceed it); the shortfall is recorded.
- `shadow` copies the last account's tweets in random order. File order favoured tweets that the operation also retweeted.
- "Pushed tweets" counted the extra tweets instead of the payload; corrected.
- `sim` leaves out tweets retweeted by one account only.
- Known limit: the training copies of `multi_aug` draw strategies at random, so a strategy can be missing, and `mid` copies
  fall short of their target. For the full run the strategies should be taken in turn.

## Added after the Honduras results were seen (exploratory)
Extra retweets changed the networks of genuine accounts, and `multi` flagged up to about 40% of them at the fixed
threshold. Escaped payload at the fixed threshold therefore hides a cost that falls on genuine accounts. `recal5` and
`recal1` set the threshold again on genuine validation accounts in the changed networks. D1 to D3 still use the fixed threshold.

## Outcome of the pilot (seeds 900 to 902, `records/pilot.jsonl`)
Escaped payload of `multi`, the best network detector without attack, in percent (mean of three seeds):

| | Honduras, fixed threshold | Honduras, `recal5` | UAE, fixed threshold | UAE, `recal5` |
|---|---|---|---|---|
| no attack | 0.9 | 0.9 | 0.0 | 0.0 |
| `random` 2 | 3.1 | 28.8 | 44.3 | 52.1 |
| `shadow` 0.5 | 14.0 | 26.1 | 16.9 | 18.3 |
| `shadow` 2 | 7.3 | 37.3 | 49.1 | 55.5 |
| `edge` 2 | 32.1 | 31.7 | 31.8 | 31.8 |

- D1 holds: `mlp` lets 55.2 and 60.6 escape, 54 and 61 points more than `multi`.
- D2 does not hold. Best action strategy: +13.1 in Honduras (15 needed) and +49.1 in UAE. Branch (b) fails in UAE.
  With `recal5` the gains are +36.4 and +55.5, but this threshold was added after the Honduras results were seen, so
  it does not count as passing the rule. It needs new seeds and new operations.
- D3 holds. `multi` under `shadow` 2 in UAE: 49.1 of the payload escapes, 21.3 of the accounts with payload are missed.
  For `multi` in Honduras the largest gap is 9.6 (under `edge`); `mlp` shows 18.9 there.
- Genuine accounts flagged by `multi` at the fixed threshold rise from 3.4 to 42.1 in Honduras (`shadow` 2) but only from
  5.3 to 6.4 in UAE. In the Honduras data the operation is half of all accounts, so this side effect may come from the
  sample. It is not a general result.
- `multi_aug` holds escape to 1.1 or less in UAE (`recal5`). In Honduras it lets up to 19.0 escape, and one of three seeds
  already lets 12.9 escape without attack. It was trained on the same family of strategies as the attacks.
