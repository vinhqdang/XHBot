# Papers read for the comparison

`open_access/` holds papers under CC BY 4.0. `restricted/` is ignored by git: IEEE and Elsevier papers may not be
redistributed, so only their DOIs and the reading notes below are in the repository.

| Paper | Venue | DOI | File |
|---|---|---|---|
| CSC (Qian, Zhao, Niu) | CIKM 2026 | https://doi.org/10.1145/3799682.3840971 | `open_access/2026_CIKM_CSC_Qian.pdf` |
| MPS-Bot (Li, Zhang, Zhang, Wu) | WWW 2026 | https://doi.org/10.1145/3774904.3792485 | `open_access/2026_WWW_MPS-Bot_Li.pdf` |
| OTPCL (Xu et al.) | KDD 2026 | https://doi.org/10.1145/3770855.3818069 | `open_access/2026_KDD_OTPCL_Xu.pdf` |
| RoBCtrl (Yang et al.) | ACM TKDD 20(9), 2026 | https://doi.org/10.1145/3847302 | `open_access/2026_TKDD_RoBCtrl_Yang.pdf` |
| Coordinated behaviour survey (Mannocci et al.) | ACM Comput. Surv. 58(16), 2026 | https://doi.org/10.1145/3839225 | `open_access/2026_CSUR_CoordinatedBehaviorSurvey_Mannocci.pdf` |
| Directional R-GCN (Fernandes et al.) | ICORIS 2026 | https://doi.org/10.1109/ICORIS71889.2026.11768361 | restricted |
| ReMiBot | IEEE TCSS 2026 | https://doi.org/10.1109/TCSS.2026.3748954 | restricted |
| HEDGE (Liu, Lin, Wang) | IEEE TIFS 21, 2026 | https://doi.org/10.1109/TIFS.2026.3744622 | restricted |
| TS-AGA (Li et al.) | Inf. Process. Manag. 64, 2027 | https://doi.org/10.1016/j.ipm.2026.105325 | restricted |

## Results reported on MGTAB (percent)

| Paper | GCN acc / F1 | Own method acc / F1 | F1 definition | Relations | Split |
|---|---|---|---|---|---|
| Fernandes et al. | 87.64 / 85.61 | 89.02 / 87.18 | macro (stated) | all 7 | 60/20/20, 5 seeds |
| ReMiBot | 85.86 / 79.79 | 91.27 / 89.02 | macro (stated) | follower, friend | 7:2:1, 5 runs |
| MPS-Bot | 85.20 / 79.09 | 91.22 / 88.57 | macro (inferred) | follower, friend | as in earlier studies, 5 runs |
| TS-AGA | 80.59 / 73.91 | 92.71 / 90.38 | macro (inferred) | six (table) or seven (text) | 7:2:1, 5 runs |
| HEDGE | 84.02 / 72.98 | 91.08 / 85.27 | bot class (inferred) | all 7 | not checked |
| RoBCtrl (clean graph) | 78.50 / 67.90 | attack paper; GraphSAGE 85.67 / 81.93 | macro (stated) | all 7 (from edge count) | not checked |

"Inferred" means recovered from the reported accuracy, precision, recall and F1 with `check_f1_definition.py`, assuming
the test set has the MGTAB bot share (2,748 of 10,199).

**Mixed F1 definitions.** The same arithmetic indicates that two tables put bot-class and macro F1 in one column.
In the MPS-Bot table, SEBot (82.06) and BotHP (82.97) fit bot-class F1 while the other methods, MPS-Bot included, fit macro F1.
In the TS-AGA table, RGT, SeBot, CAGCL and BSG4Bot fit or come close to bot-class values while TS-AGA fits macro F1; HGT, SimpleHGN
and BotMoE are unclear. This is an inference, not something the papers state. Do not compare F1 across these tables.

## Notes

**Fernandes et al.** MLP macro-F1 84.92. An edge gate costs 0.80-1.37 points on the bot task. Gates stay near one. The authors
attribute this to high homophily and say they did not run a control with all gates forced to one. They warn that injecting
cross-class edges leaks labels in transductive evaluation.

**ReMiBot.** Edge reliability q supervised by label agreement on train-train edges (targets 0.85 / 0.15); clean branch weighted by q,
mismatch branch by 1-q, gated residual fusion. Ablation macro-F1: unweighted 85.77, confidence weighting 86.64, full 89.02; self features
only 85.28. Test-test edge AUROC 0.897. F1 rises from 89.02 to 89.27 when cross-class edges are injected at 100%.
Settings: hidden 256, lr 1e-3, dropout 0.3, 200 epochs; loss weights edge 0.20, balance 0.05, auxiliary 0.05, gate 0.05.

**MPS-Bot.** Message passing over 2-simplexes and user-specific relation attention. No structure-free baseline in the main table.

**OTPCL.** Optimal-transport pseudo-labels; removes an edge when both endpoints have reliable pseudo-labels that differ. TwiBot-20:
node homophily 0.5811 to 0.6145 after purification; removing the purification step costs 1.02 accuracy points. Not run on MGTAB.

**CSC.** Calibrated late fusion of graph, profile, text and inconsistency experts. Extra graph-side controls give no consistent gain on
TwiBot-22. Not run on MGTAB.

**HEDGE.** Hyperbolic feature transform, variational edge features and a reliability gate. States that cross-class edges get lower
reliability but shows it only as a distribution plot, with no edge-level AUC. A random forest on account features
(Varol et al.) scores 79.23 on MGTAB, above its GCN (72.98).

**TS-AGA.** Edge-drop probabilities from semantic and degree penalties for contrastive views. TwiBot-20 retention: bot-bot 86.0%,
human-human 71.9%, human-bot 64.0%, i.e. a cross/within ratio of 0.74 at bots. With a GCN backbone on MGTAB the augmentation lowers F1
(73.91 to 72.98); with RGCN it raises it (87.97 to 91.36). The full model is given as 90.38 in the main table and 91.36 in the
ablation table. Existing benchmarks have no ground truth for deceptive edges, as the authors note.

**RoBCtrl.** Reinforcement-learning attack that adds generated bots and edges, with a GCN surrogate. On MGTAB-Large it cuts GCN macro-F1 from
78.93 to 47.55 and bot recall from 67.14 to 9.19, but GraphSAGE only from 82.50 to 81.49. The authors attribute this to neighbour
sampling; keeping an account's own features separate from its neighbours is an untested alternative explanation. On MGTAB the clean AirGNN
and GAT baselines already find almost no bots (recall 0.71 and 1.41), so attack drops on them say little.

**Coordinated behaviour survey.** Most methods are unsupervised because labelled data are scarce; co-retweet networks are a common choice.
Open problems named include principled validation, null models for baseline behaviour, and theory-driven approaches.

**Deniz and Yilmaz.** Simulation of bots under independent-cascade and Markov spreading models (SSRN 7226332). No empirical network or
detector; cited for the diffusion side only.
