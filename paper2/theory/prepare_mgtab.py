"""Convert the released MGTAB tensors to the single .npz read by the scripts in this repository.

Usage: python prepare_mgtab.py /path/to/MGTAB mgtab.npz
Input files: edge_index.pt, edge_type.pt, features.pt, labels_bot.pt. The output holds the dataset itself, which is
licensed CC BY-NC-ND 4.0: keep it local and do not redistribute it.
"""
import os, sys
import numpy as np, torch

src, out = sys.argv[1:3]
load = lambda f: torch.load(os.path.join(src, f + ".pt"), map_location="cpu", weights_only=True).numpy()
np.savez(out, edge_index=load("edge_index"), edge_type=load("edge_type"), X=load("features").astype(np.float32),
         label_bot=load("labels_bot"))
