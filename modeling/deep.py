"""Article 1: composition-only deep models vs LightGBM, single-task and multi-task, with uncertainty.

Models (own PyTorch re-implementations, same ideas as the published ones):
  Roost-like   : weighted soft-attention message passing over the element "dense graph"
                 (Goodall & Lee, Nat. Commun. 2020)
  CrabNet-like : transformer encoder over element tokens + fractional-amount encoding
                 (Wang et al., npj Comput. Mater. 2021)
Both use mat2vec element embeddings (as in the originals) and a heteroscedastic Gaussian head
(mean + variance per task); a 3-member ensemble gives epistemic uncertainty on top.

Splits are defined once per formula and shared by every model, so numbers are comparable:
  formula-grouped 5-fold | time split (formula first reported <=2018 -> >=2020) | leave-one-family-out

Run:  ../.venv/bin/python deep.py [--quick]
Out:  results/deep_metrics.csv, results/deep_pred.csv
"""
import argparse, math, time, warnings
import numpy as np, pandas as pd, torch, torch.nn as nn
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from pymatgen.core import Composition, Element
import lightgbm as lgb
from baselines import load, select_records, featurize, TARGETS, OUT

warnings.filterwarnings("ignore")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
TASKS = list(TARGETS)            # d33, TC, kp, Pr, Ec, Qm
MAIN = ["d33", "TC"]
MAXEL = 12
ELEM_FEATS = "mat2vec+magpie"   # or "mat2vec" (as in the original papers)


# ------------------------------------------------------------------ data
def build_table():
    d = load()
    tabs = []
    for t in TASKS:
        r = select_records(d, t, clean=True, verbose=False)
        tabs.append(r.groupby("formula").y.median().rename(t))
    Y = pd.concat(tabs, axis=1)
    meta = d.groupby("formula").agg(family=("family", "first"), first_year=("year", "min"))
    Y = Y.join(meta, how="left")
    Y = Y[Y.index.map(lambda f: len(Composition(f).elements) <= MAXEL)]
    return Y


def element_tensors(formulas, els=None):
    from matminer.utils.data import MatscholarElementData
    m2v = MatscholarElementData()
    if els is None:
        els = sorted({str(e) for f in formulas for e in Composition(f).elements}, key=lambda e: Element(e).Z)
    idx = {e: i + 1 for i, e in enumerate(els)}                      # 0 = padding
    E = np.zeros((len(els) + 1, 200), np.float32)
    for e, i in idx.items():
        try:
            E[i] = [m2v.get_elemental_property(Element(e), p) for p in m2v.prop_names]
        except Exception:
            pass
    if ELEM_FEATS == "mat2vec+magpie":   # append standardised Magpie elemental properties
        from matminer.featurizers.composition import ElementProperty
        ep = ElementProperty.from_preset("magpie")
        M = np.array([[ep.data_source.get_elemental_property(Element(e), p) for p in ep.features]
                      for e in els], np.float64)
        M = (M - np.nanmean(M, 0)) / (np.nanstd(M, 0) + 1e-9)
        M = np.nan_to_num(M).astype(np.float32)
        E = np.concatenate([E, np.vstack([np.zeros((1, M.shape[1]), np.float32), M])], 1)
    Z = np.zeros((len(formulas), MAXEL), np.int64); W = np.zeros((len(formulas), MAXEL), np.float32)
    for k, f in enumerate(formulas):
        c = Composition(f)
        for j, e in enumerate(c.elements):
            Z[k, j] = idx[str(e)]; W[k, j] = c.get_atomic_fraction(e)
    return torch.tensor(E), torch.tensor(Z), torch.tensor(W)


def splits(Y, rep=0):
    f = np.arange(len(Y))
    out = [("formula-grouped", k, tr, te) for k, (tr, te) in
           enumerate(KFold(5, shuffle=True, random_state=rep).split(f))]
    fy = Y.first_year.values
    out.append(("time", 0, np.where(fy <= 2018)[0], np.where(fy >= 2020)[0]))
    for fam in Y.family.value_counts().index:
        sel = (Y.family == fam).values
        if fam == "other" or (Y.loc[sel, MAIN].notna().sum() < 10).all():
            continue
        out.append((f"LOFO:{fam}", 0, np.where(~sel)[0], np.where(sel)[0]))
    return out


# ------------------------------------------------------------------ models
def mlp(i, h, o, n=2, drop=0.1):
    layers, d = [], i
    for _ in range(n):
        layers += [nn.Linear(d, h), nn.SiLU(), nn.Dropout(drop)]; d = h
    return nn.Sequential(*layers, nn.Linear(d, o))


class RoostLike(nn.Module):
    def __init__(self, E, n_tasks, d=96, layers=3, heads=3):
        super().__init__()
        self.E = nn.Embedding.from_pretrained(E, freeze=True)
        self.inp = nn.Linear(E.shape[1] + 1, d)
        self.gate = nn.ModuleList([nn.ModuleList([mlp(2 * d, d, 1, 1) for _ in range(heads)]) for _ in range(layers)])
        self.msg = nn.ModuleList([nn.ModuleList([mlp(2 * d, d, d, 1) for _ in range(heads)]) for _ in range(layers)])
        self.pgate = nn.ModuleList([mlp(d, d, 1, 1) for _ in range(heads)])
        self.pmsg = nn.ModuleList([mlp(d, d, d, 1) for _ in range(heads)])
        self.head = mlp(d, 2 * d, 2 * n_tasks, 2)

    @staticmethod
    def wsoftmax(logits, w, mask):               # Roost's fraction-weighted softmax
        logits = logits.masked_fill(~mask, -1e9)
        a = w * torch.exp(logits - logits.max(-1, keepdim=True).values)
        return a / a.sum(-1, keepdim=True).clamp_min(1e-12)

    def forward(self, Z, W):
        mask = Z > 0
        h = self.inp(torch.cat([self.E(Z), W.unsqueeze(-1)], -1))
        B, N, D = h.shape
        pair = torch.cat([h.unsqueeze(2).expand(B, N, N, D), h.unsqueeze(1).expand(B, N, N, D)], -1)
        for gates, msgs in zip(self.gate, self.msg):
            upd = 0
            for g, m in zip(gates, msgs):
                a = self.wsoftmax(g(pair).squeeze(-1), W.unsqueeze(1), mask.unsqueeze(1))
                upd = upd + torch.einsum("bij,bijd->bid", a, m(pair))
            h = h + upd / len(gates)
            pair = torch.cat([h.unsqueeze(2).expand(B, N, N, D), h.unsqueeze(1).expand(B, N, N, D)], -1)
        pooled = 0
        for g, m in zip(self.pgate, self.pmsg):
            a = self.wsoftmax(g(h).squeeze(-1), W, mask)
            pooled = pooled + torch.einsum("bi,bid->bd", a, m(h))
        return self.head(pooled / len(self.pgate))


class FracEncoder(nn.Module):
    """Sinusoidal encoding of the fraction and of log-fraction (as CrabNet)."""
    def __init__(self, d):
        super().__init__()
        self.d = d // 4
        self.register_buffer("freq", torch.exp(torch.linspace(0, math.log(1000), self.d)))

    def forward(self, W):
        lin = W.unsqueeze(-1) * self.freq * math.pi
        lg = (torch.log2(W.clamp_min(1e-6)) / 20 + 1).unsqueeze(-1) * self.freq * math.pi
        return torch.cat([lin.sin(), lin.cos(), lg.sin(), lg.cos()], -1)


class CrabNetLike(nn.Module):
    def __init__(self, E, n_tasks, d=128, layers=3, heads=4):
        super().__init__()
        self.E = nn.Embedding.from_pretrained(E, freeze=True)
        self.inp = nn.Linear(E.shape[1], d)
        self.frac = FracEncoder(d); self.fproj = nn.Linear(4 * (d // 4), d)
        enc = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(enc, layers)
        self.head = mlp(d, 2 * d, 2 * n_tasks, 2)

    def embed(self, Z, W):
        mask = Z > 0
        x = self.inp(self.E(Z)) + self.fproj(self.frac(W))
        x = self.tr(x, src_key_padding_mask=~mask)
        return (x * W.unsqueeze(-1)).sum(1)          # fraction-weighted pooling

    def forward(self, Z, W):
        return self.head(self.embed(Z, W))


ARCHS = {"Roost-like": RoostLike, "CrabNet-like": CrabNetLike}


# ------------------------------------------------------------------ training
def gnll(out, y, n_tasks):
    mu, logv = out[:, :n_tasks], out[:, n_tasks:].clamp(-8, 5)
    m = ~torch.isnan(y)
    yy = torch.where(m, y, mu.detach())
    # Roost's "robust L1": Laplace NLL with sigma = std (robust to the label noise in this dataset)
    logs = 0.5 * logv
    l = math.sqrt(2) * (yy - mu).abs() * torch.exp(-logs) + logs
    per_task = (l * m).sum(0) / m.sum(0).clamp_min(1)
    return per_task[m.any(0)].mean()


def train_one(arch, E, Z, W, Y, seed, epochs, bs=128, lr=5e-4, init_state=None, enc_lr_mult=1.0, weight_decay=1e-4,
              patience=80, verbose=False):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    n, T = Y.shape
    perm = rng.permutation(n); nv = max(int(0.1 * n), 5)
    va, tr = perm[:nv], perm[nv:]
    model = ARCHS[arch](E, T).to(DEV)
    if init_state is not None:   # transfer: copy every pretrained tensor whose shape fits (all but the output layer)
        own = model.state_dict()
        model.load_state_dict({k: v for k, v in init_state.items() if k in own and own[k].shape == v.shape},
                              strict=False)
    head = [p for n, p in model.named_parameters() if n.startswith("head.")]
    body = [p for n, p in model.named_parameters() if not n.startswith("head.") and p.requires_grad]
    opt = torch.optim.AdamW([{"params": body, "lr": lr * enc_lr_mult}, {"params": head, "lr": lr}],
                            lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr * enc_lr_mult, lr], total_steps=epochs * math.ceil(len(tr) / bs))
    Zd, Wd, Yd = Z.to(DEV), W.to(DEV), Y.to(DEV)
    best, best_state, bad = 1e9, None, 0
    for ep in range(epochs):
        model.train()
        idx = torch.tensor(rng.permutation(tr), device=DEV)
        for b in idx.split(bs):
            opt.zero_grad()
            loss = gnll(model(Zd[b], Wd[b]), Yd[b], T)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
        model.eval()
        with torch.no_grad():
            vl = gnll(model(Zd[va], Wd[va]), Yd[va], T).item()
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad > patience:
                break
        if verbose and ep % 5 == 0:
            print(f"    epoch {ep} val {vl:.4f} best {best:.4f}", flush=True)
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict(models, Z, W, T):
    mus, vars_ = [], []
    for m in models:
        m.eval()
        out = torch.cat([m(Z[i:i + 512].to(DEV), W[i:i + 512].to(DEV)) for i in range(0, len(Z), 512)])
        mus.append(out[:, :T].cpu()); vars_.append(out[:, T:].clamp(-8, 5).exp().cpu())
    mu = torch.stack(mus); var = torch.stack(vars_)
    return mu.mean(0).numpy(), (var.mean(0) + mu.var(0, unbiased=False)).sqrt().numpy()


def lgb_predict(Xtr, ytr, Xte, seed=0):
    m = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=5,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0,
                          random_state=seed, verbose=-1)
    return m.fit(Xtr, ytr).predict(Xte)


def metrics(y, p, s=None):
    out = dict(n_test=len(y), MAE=mean_absolute_error(y, p), R2=r2_score(y, p),
               Spearman=spearmanr(y, p).statistic)
    if s is not None:
        e = np.abs(y - p)
        out.update(unc_spearman=spearmanr(s, e).statistic, cov90=float(np.mean(e <= 1.645 * s)),
                   cov68=float(np.mean(e <= s)))
    return out


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--ens", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--elem", default="mat2vec+magpie", choices=["mat2vec", "mat2vec+magpie"])
    ap.add_argument("--rep", type=int, default=0, help="repeat index: changes CV shuffling and model seeds")
    a = ap.parse_args()
    global ELEM_FEATS; ELEM_FEATS = a.elem

    Y = build_table()
    print("formulas:", len(Y), {t: int(Y[t].notna().sum()) for t in TASKS})
    E, Z, W = element_tensors(list(Y.index))
    X = featurize(list(Y.index)).values
    Yv = Y[TASKS].values.astype(np.float32)
    sp = splits(Y, a.rep)
    if a.quick:
        sp = sp[:1]
    print("splits:", [s[0] for s in sp])

    rows, preds = [], []

    def record(split, fold, model, mode, task, te, mu, sd=None):
        y = Yv[te, TASKS.index(task)]; ok = ~np.isnan(y)
        preds.append(pd.DataFrame(dict(split=split, fold=fold, model=model, mode=mode, task=task,
                                       formula=Y.index[te][ok], y=y[ok], mu=mu[ok],
                                       sigma=(sd[ok] if sd is not None else np.nan))))

    t0 = time.time()
    for split, fold, tr, te in sp:
        for ti, task in enumerate(TASKS):
            if split != "formula-grouped" and task not in MAIN:
                continue
            trk = tr[~np.isnan(Yv[tr, ti])]; tek = te[~np.isnan(Yv[te, ti])]
            if len(tek) < 5:
                continue
            # LightGBM baseline on the same split
            record(split, fold, "LightGBM-Magpie", "single", task, tek, lgb_predict(X[trk], Yv[trk, ti], X[tek]))
            # deep single-task
            mu_, sd_ = Yv[trk, ti].mean(), Yv[trk, ti].std()
            ys = torch.tensor((Yv[trk, ti:ti + 1] - mu_) / sd_)
            for arch in ARCHS:
                ms = [train_one(arch, E, Z[trk], W[trk], ys, 100 * a.rep + s, a.epochs) for s in range(a.ens)]
                m, s = predict(ms, Z[tek], W[tek], 1)
                record(split, fold, arch, "single", task, tek, m[:, 0] * sd_ + mu_, s[:, 0] * sd_)
        # deep multi-task (all six properties, test formulas removed for every property)
        mu_all, sd_all = np.nanmean(Yv[tr], 0), np.nanstd(Yv[tr], 0)
        ys = torch.tensor((Yv[tr] - mu_all) / sd_all)
        for arch in ARCHS:
            ms = [train_one(arch, E, Z[tr], W[tr], ys, 100 * a.rep + s, a.epochs) for s in range(a.ens)]
            m, s = predict(ms, Z[te], W[te], len(TASKS))
            for ti, task in enumerate(TASKS):
                if split != "formula-grouped" and task not in MAIN:
                    continue
                if (~np.isnan(Yv[te, ti])).sum() >= 5:
                    record(split, fold, arch, "multi", task, te, m[:, ti] * sd_all[ti] + mu_all[ti],
                           s[:, ti] * sd_all[ti])
        print(f"{split} fold {fold} done  ({(time.time() - t0) / 60:.1f} min)", flush=True)
        P = pd.concat(preds); P.to_csv(OUT / (f"deep_pred_{a.elem}" + (f"_rep{a.rep}" if a.rep else "") + ("_quick" if a.quick else "") + ".csv"), index=False)

    # metrics: pooled over the folds of each split
    for (split, model, mode, task), g in P.groupby(["split", "model", "mode", "task"]):
        sig = g.sigma.values if g.sigma.notna().all() else None
        rows.append(dict(split=split, model=model, mode=mode, task=task, **metrics(g.y.values, g.mu.values, sig)))
    M = pd.DataFrame(rows)
    M.to_csv(OUT / (f"deep_metrics_{a.elem}" + (f"_rep{a.rep}" if a.rep else "") + ("_quick" if a.quick else "") + ".csv"), index=False)
    pd.set_option("display.width", 220)
    print(M[~M.split.str.startswith("LOFO")].round(3).to_string(index=False))
    lofo = M[M.split.str.startswith("LOFO")].groupby(["model", "mode", "task"])[["R2", "MAE", "Spearman"]].median()
    print("\nLOFO medians\n", lofo.round(3).to_string())


if __name__ == "__main__":
    main()
