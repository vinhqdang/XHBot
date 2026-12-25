# Novelty check, December 2026 (search on alphaXiv, papers read in text)

Preprint-centred search: arXiv, bioRxiv, medRxiv, alphaXiv. Journal-only papers are not covered.

## Prior work that the manuscript does not cite and that covers part of its theory

**Wang et al., ICML 2024, arXiv 2401.09125, Theorem 2.** For any class priors, any class-pair edge probabilities and class-wise degrees, one averaging
round multiplies the separability by F = ||sqrt(D_k) m_k - sqrt(D_t) m_t|| / sqrt(2), up to 1 +- o(1); averaging helps iff F > 1.
With two classes, equal degree D, m_B = (1-rho, rho), m_H = (c rho, 1 - c rho): F = sqrt(D) |1 - (1+c) rho|, so F > 1 below the crossover gives
rho* = (1 - D^(-1/2)) / (1+c). This is our closed form, also for unequal class sizes. It uses the Bayes rule of each representation.

**Ghogho, 2024, arXiv 2407.15284, Eqs. 5-7, 9 and 17.** Eq. 6 contains the mixture variance of the averaged attributes for class-specific mixing. Eq. 17: when own
attributes and the neighbour sum are concatenated, the deflection is the attribute-only value plus a non-negative term, so an ideal
classifier with a separate ego term is never hurt.

Consequences. The claims "our contribution is the class-imbalanced case", "a mixture-variance contribution that a naive calculation misses", "practitioners have no
criterion", and "extending the analysis to classifiers with a separate ego term is the next step" are wrong as worded and must be changed before submission.
What we can still claim against the papers read: the one-parameter strategic form (eta = c rho, prevalence as a robustness parameter), imperfect
pruning with its loss of effective degree, the finite-degree backtracking result, the measurement of rho, the test on 17 relations with controls,
and one-way against two-way ties.

Numerical check. The root of Wang et al.'s F = 1 equals our closed form in all nine settings tried (degree x prevalence). At D = 16, pi_B = 0.3, r = 2, the neighbour part of Ghogho's
Eq. 17 with equally weighted class covariances gives a crossover of 0.4642, against 0.4644 for our exact mixture (0.4686 with prior weights).

## Attack and defence

| Paper | What it does | Effect on us |
|---|---|---|
| BoCloak, ICML 2026, 2602.00318 | Test-time ties; genuine follow-backs forbidden. Tests GNNGuard, GRAND, RobustGCN, NoisyGNN. App. X suggests hardening with feasible ties; no such test in the pages read | One-way threat model is not ours. Hardening a bot detector in this way is not open either, see BotVA |
| BotVA, IJCAI 2026, doi 10.24963/ijcai.2026/358 | Bot detector trained against a generator that injects bot-human ties, one-way except for the top 10% of bots by degree. Fig. 6: F1 on TwiBot-20 with 0-25% random extra bot-human ties | Training a bot detector with forged ties is not new. Not reported there: ties at multiples of the degree, comparison under attack with a classifier without the network (its feature-based baselines appear on the original graph only), false positives, results per relation, disclosed operations |
| Galli et al., IEEE NCA 2025, 2608.24454 | GraphSAGE for network intrusion, trained with injected benign edges; clean F1 kept, detection under attack much higher | Our `sage_aug` is the same idea in another domain; not a new method |
| Heijmans et al., 2610.31718 | Adversarial training against rewired outgoing transactions | Same conclusion for money laundering |
| Choi et al. (MonTi), AAAI 2025, 2412.18370 | New nodes injected at test time against fraud detectors, camouflage filters included | Vulnerability of filtering detectors is known |
| Abdulla et al., 2612.07266 | When insertion-only attacks on cascade detectors work: relevance and reachability | Closest in spirit; whole cascades, not accounts |
| Zhu et al., KDD 2022, 2106.07767, Thm. 3 | Enough ego weight reduces the attack loss | Already cited; cite the theorem where we predict the role of the ego term |

## Also to cite

Ness et al. 2608.14823 (part of the failure on heterophilic nodes lies in the classifier head); Di Marco et al. 2609.24398 (reach of coordinated accounts in cascades and retweet networks);
Tian and Rizoiu 2611.27156 (detectors trained against adaptive operations, no ties modelled); Shahriari-Mehr et al. 2508.20231 (recovery guarantees; balanced classes).
Not citable: 2606.10249, withdrawn by its authors.
