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
