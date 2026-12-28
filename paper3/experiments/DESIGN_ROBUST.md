# Robustness analyses (written before any of them was run)

Occasion: comments on the draft. The question is which conclusions depend on choices we made. These runs are
secondary analyses. They add no hypothesis and do not replace the main analysis (DESIGN_FULL.md).

Common to all: detectors Multi and Aug, conditions clean and shadow c=2, protocol and code of full.py. Main threshold: reset, 5% of
genuine validation accounts; the other three thresholds are recorded too. Scores of all accounts are stored, so that
curves over the observed false-positive rate need no new run. Seeds 1000-1009 for part A, 1000-1004 for parts B-F (cost).

A. Reference (all ten seeds; must reproduce records/full_main.jsonl.gz exactly for Multi and Aug)
 A1 payload definitions: all retweets (as in the paper); retweets of tweets with a campaign hashtag; retweets of tweets
    that at least 2 (and at least 5) operation accounts retweeted in the original records.
 A2 tie-breaking: the clean and the hidden networks rebuilt with 5 other seeds of the random tie-break, everything else
    fixed. Reported: Jaccard similarity of the links and the SD of the escaped payload.
 A3 which network carries the damage: the hidden version of one network only, and of all networks but one.
 A4 steps from added links to rebuilt networks (shadow c=2), all with genuine accounts as partners:
    edge       as in the paper: ceil(2 n_i) one-way links in networks 0 and 3
    one_way    per account and network as many links as the rebuilt network adds, random partners, one-way
    two_way    the same, both directions
    partners   the links to genuine accounts that the rebuilt network adds, both directions, nothing removed
    rebuilt    the rebuilt networks (the paper)
B. Population (the campaign-hashtag filter of the paper uses the labels of all accounts)
 B1 training labels only: accounts with at least 5 tweets are split first; campaign hashtags come from the tweets of
    training accounts alone (at least 5 uses by training operation accounts, higher rate per tweet than among training
    genuine accounts); the filter is then applied to all three parts.
 B2 no hashtag filter: all accounts with at least 5 tweets.
C. Network construction, one change at a time: u_max 50, 200; q 25, 100; links weighted by the number of shared items
    (networks 3 and 4); co-retweets counted only if the two retweets are at most 24 hours apart.
D. Known share of the operation: 10%, 25%, 50% of the operation accounts of the training and validation sets keep their
    label, the rest is unlabelled. Genuine labels and the test set are unchanged. Cover for Aug comes from the known ones only.
E. Time: records are divided at the median time of the operation's retweets. Training and validation use networks of the
    first part, thresholds and test use networks of the second part. Hiding happens in the second part.
F. Other operation: Multi and Aug of part A applied without retraining to the other population (attributes
    standardised with the statistics of the target, thresholds from its genuine validation accounts).

What we will say: a conclusion is called robust to a choice only if, for every variant, hiding still raises the escaped
payload of Multi and Aug still lets less escape than Multi, with 95% intervals over seeds that exclude zero, in both
operations. Any variant where this fails is named in the text.
