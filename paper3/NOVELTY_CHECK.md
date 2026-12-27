# Novelty check for paper 3 (27 December 2026)

Question: when accounts of an information operation hide from network-based detection by changing what
they do, how much of the content they push still escapes, and what does hiding cost them?

Searched: alphaXiv (four queries) and the web (three queries), terms on coordinated behaviour, co-retweet
networks, evasion, camouflage, cover activity, amplification and removal of accounts. "Read" below means the
passages relevant to the question were read, not the whole paper.

| Work | Status | What it does | What it does not do |
|---|---|---|---|
| Elmas et al., arXiv 2604.10566 | read | Removes top coordinated amplifiers; 9 accounts carry 18.6% of 237 misleading retweets | States that its takedown analysis does not account for behavioural adaptation |
| Tian and Rizoiu, arXiv 2611.27156 | read | Agents and detectors adapt in turn; agents choose emotion, post type and timing; predicted engagement against evasion | Agents do not choose which accounts or tweets to retweet; networks are not rebuilt; retweets that escape are not counted |
| Di Marco et al., arXiv 2609.24398 | read | Influence of operation accounts in cascades and retweet networks, UAE included | Labels are taken as given; no detector, no evasion |
| Iannucci et al., arXiv 2610.37970 | read | Limits of detecting coordination from timing, 26 operations | No accounts that respond to detection |
| La Gatta et al., arXiv 2603.23796 (agent from Kumar et al., WWW 2025) | read | Reinforcement-learning bots trade influence against suspension on an experimental platform of 305 accounts | Detector is a random forest on account features; not measured on real operations |
| BotVA (IJCAI 2026), BoCloak (2602.00318) | read for paper 2 | Added ties fool graph detectors; BotVA trains against them | Ties are edited directly; the actions that would create them and the content pushed are not modelled |
| Abdulla et al., arXiv 2612.07266 | read for paper 2 | Budgeted insertion of engagement against misinformation classifiers | Attacks the classifier of a news item, not the detector of accounts |
| Silva et al., arXiv 2610.17533 | read in full | Null model conditioned on activity and popularity, several indicators, nine operations, UAE included | No accounts that respond to detection |
| Panayiotou et al., arXiv 2609.21959 | read in full | Length and stride of the time window, 14 operations, UAE included | No evasion. Our networks use no time window; stated as a limitation |
| Li et al., arXiv 2607.15114 | read in full | Reach of coordinated content in simulated recommenders | No detector of accounts; adaptive campaigns are stated as not covered |
| Ariyarathne et al., WebSci 2026 (arXiv 2603.03128) | abstract | Amount of behaviour change as a detection signal | Does not simulate evasion or count content, as far as the abstract shows |

## Gap that the paper tests

1. Hiding is modelled as **actions** (extra retweets, or fewer pushed retweets). All networks are rebuilt from
   the changed activity. The studies above that add ties edit the network directly.
2. The outcome is the **share of pushed retweets that escapes**, not the share of accounts missed.
3. The **price** of hiding is reported: extra retweets per pushed retweet, or pushed retweets given up.

No work combining these was found. That is a statement about these searches, not proof that none exists.
Not claimed as new: that added ties fool graph detectors, adaptive operations in general, or measuring the
effect of removing accounts.

## Boundary with paper 2 (JCSO-D-26-00587, under review)

Paper 2 asks when neighbour averaging separates the classes, with theorems on the camouflage ratio. Paper 3
has no theorem, uses tweet-level records that paper 2 does not use, and measures content. It cites paper 2.

The searches were repeated on 27 December 2026 before writing, with the same outcome. Manuscript: `manuscript/hiding.tex`.
