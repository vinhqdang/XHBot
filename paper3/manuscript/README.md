# Manuscript of paper 3 (draft, not submitted)

- `hiding.tex`, `hiding.pdf`: manuscript. `cover_letter.tex`, `cover_letter.pdf`: letter to the editors of the Collection.
- `make_results.py`: writes the tables `tab_*.tex` and the figures with results from `../experiments/records`.
- `make_example.py`: computes the worked example with the network rule of `paper2/experiments/build_io.py`; writes `tab_example.tex`, `figures/example.pdf` and `figures/pipeline.pdf`.
- `make_robust.py`: writes `tab_robust*.tex`, `tab_ladder.tex`, `tab_layers.tex` and `figures/curves.pdf` from `../experiments/records/robust.jsonl.gz`, which `../experiments/analyse_robust.py` computes from the runs of `../experiments/robust.py` (design: `../experiments/DESIGN_ROBUST.md`).
- Build: `python make_results.py`, `python make_robust.py`, `python make_example.py`, then `pdflatex hiding.tex` three times.

Before submission: confirm the author list, the funding statement and the declarations against the journal's current policy.
