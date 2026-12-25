"""Classifier used by run_inputs.py and check_inputs_scaling.py."""
import torch, torch.nn.functional as F
import models as M
from sklearn.metrics import f1_score, balanced_accuracy_score


def fit(Z, y, tr, va, te, seed, kind):
    torch.manual_seed(seed)
    d = Z.shape[1]
    net = M.MLP(d) if kind == "mlp" else torch.nn.Linear(d, 2)
    opt = torch.optim.Adam(net.parameters(), lr=M.LR, weight_decay=M.WD)
    w = M._cw_weights(y[tr])
    Zt, Zv, Zs, yt = Z[tr], Z[va], Z[te], torch.from_numpy(y[tr])
    best, out = -1.0, None
    for ep in range(1, M.EPOCHS + 1):
        net.train(); opt.zero_grad()
        F.cross_entropy(net(Zt), yt, weight=w).backward(); opt.step()
        if ep % M.EVAL_EVERY == 0:
            net.eval()
            with torch.no_grad():
                f = f1_score(y[va], net(Zv).argmax(1).numpy(), average="macro")
                if f > best:
                    best, out = f, net(Zs).argmax(1).numpy()
    return f1_score(y[te], out, average="macro"), balanced_accuracy_score(y[te], out)
