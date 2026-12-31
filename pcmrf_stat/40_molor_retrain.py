"""daejangeum item C-2, layer two: MolOR retrained under OUR folds.

Layer one scored the authors' published checkpoint, which was fitted on M2OR
and may have seen our evaluation pairs. This script keeps the architecture
fixed and changes only one thing: the weights are fitted from scratch on each
training fold, so the evaluation fold is unseen by construction.

Architecture, optimiser and early stopping follow the authors' own
MolOR_canonical.json, unchanged:
  GCN 74 -> 256, 2 layers, residual, no batchnorm, dropout 0.05
  cross-attention  protein 1280 (ESM-650M per residue) x molecule 256
  predictor 1536 -> 128 -> 1
  Adam lr 2e-2, weight decay 0, batch 128, early stopping patience 30 on val AUROC

ESM-650M embeddings are frozen in MolOR (they enter as add_feats), so the
cached per-residue tensor from stage one is reused unchanged. No ESM recompute.

Trained UNWEIGHTED, which matches the authors' default checkpoint (molor.pth).
The like-for-like layer-one comparator is therefore the unweighted checkpoint;
the weighted one is reported as the stronger secondary variant.

Writes one CSV row per fold as it finishes, so an interrupted run keeps its
progress. Pass --folds to run a subset while the per-fold cost is measured.
"""
import os, sys, json, time, argparse, numpy as np, pandas as pd, torch
import torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
import sklearn; assert sklearn.__version__=="1.5.2", "folds only reproduce on scikit-learn 1.5.2, got "+sklearn.__version__
from sklearn.metrics import roc_auc_score, average_precision_score

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="olfaction")
ap.add_argument("--pairs", default="c2_pairs_ec50_OFF.csv")
ap.add_argument("--bundle", default="pcmrf_bundle.npz")
ap.add_argument("--esm-cache", default="c2_esm650m_per_residue.pt")
ap.add_argument("--out", default="molor_retrain_by_receptor.csv")
ap.add_argument("--labels", default="ec50_OFF", help="comma list: ec50_OFF,ec50_ON")
ap.add_argument("--seeds", default="42,0,1,7,2025")
ap.add_argument("--folds", default="all", help="'all' or a comma list of fold ids")
ap.add_argument("--max-epochs", type=int, default=300)
ap.add_argument("--patience", type=int, default=30)
ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = ap.parse_args()
sys.path.insert(0, os.path.abspath(a.repo))

from dgllife.utils import SMILESToBigraph, CanonicalAtomFeaturizer
from gcn_or_predictor import MolORPredictor
import dgl

dev = torch.device(a.device)
print("device", dev, flush=True)
if dev.type == "cuda":
    print("gpu", torch.cuda.get_device_name(0), flush=True)

# ---------------------------------------------------------------- pairs
df = pd.read_csv(a.pairs, sep=";")
df["r"] = df.seq_id.str.replace("s_", "", regex=False).astype(int)
df["c"] = df.mol_id.str.replace("m_", "", regex=False).astype(int)
max_len = int(df["mutated_Sequence"].str.len().max())

z = np.load(a.bundle, allow_pickle=True)
rid, cid = z["rid"], z["cid"]
LAB = {"ec50_OFF": z["y_off"], "ec50_ON": z["y_on"]}
key = {(r, c): i for i, (r, c) in enumerate(zip(df.r, df.c))}
row = np.array([key[(r, c)] for r, c in zip(rid, cid)])
sub = df.iloc[row].reset_index(drop=True)
print("subset %d pairs, %d receptors, %d compounds"
      % (len(sub), sub.r.nunique(), sub.c.nunique()), flush=True)

# ---------------------------------------------------------------- ESM (frozen, cached)
if not os.path.exists(a.esm_cache):
    sys.exit("ESM cache %s not found. Run stage one first; this script never "
             "recomputes embeddings." % a.esm_cache)
emb = torch.load(a.esm_cache, map_location="cpu")
idx_of = {s: i for i, s in enumerate(emb["ids"])}
seq_len = dict(zip(df.seq_id, df["mutated_Sequence"].str.len()))
print("esm cache", tuple(emb["mat"].shape), flush=True)

# ---------------------------------------------------------------- graphs
featz = CanonicalAtomFeaturizer()
s2g = SMILESToBigraph(add_self_loop=True, node_featurizer=featz)
uniq = df.drop_duplicates("mol_id")[["mol_id", "canonicalSMILES"]]
graphs = {}
for r in uniq.itertuples():
    g = s2g(r.canonicalSMILES)
    if g is not None:
        graphs[r.mol_id] = g
max_node = max(g.num_nodes() for g in graphs.values())
ok = sub.mol_id.isin(graphs).values
print("graphs %d, max_node %d, subset rows with a graph %d/%d"
      % (len(graphs), max_node, int(ok.sum()), len(sub)), flush=True)

cfg = json.load(open(os.path.join(a.repo, "data/configures/M2OR_Pairs/MolOR_canonical.json")))
print("config", cfg, flush=True)

def new_model(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    m = MolORPredictor(
        in_feats=featz.feat_size(),
        hidden_feats=[cfg["gnn_hidden_feats"]] * cfg["num_gnn_layers"],
        activation=[F.relu] * cfg["num_gnn_layers"],
        add_feats=1280, prot_feats=1280, gnn_attended_feats=None,
        residual=[cfg["residual"]] * cfg["num_gnn_layers"],
        mol2_prot=True, max_seq_len=max_len, max_node_len=max_node,
        batchnorm=[cfg["batchnorm"]] * cfg["num_gnn_layers"],
        dropout=[cfg["dropout"]] * cfg["num_gnn_layers"],
        predictor_hidden_feats=cfg["predictor_hidden_feats"],
        predictor_dropout=cfg["dropout"], n_tasks=1)
    return m.to(dev)

def batches(idx, bs, shuffle, rng=None):
    idx = np.asarray(idx)
    if shuffle:
        idx = idx[rng.permutation(len(idx))]
    for i in range(0, len(idx), bs):
        yield idx[i:i + bs]

def make_batch(sel):
    s = sub.iloc[sel]
    bg = dgl.batch([graphs[m] for m in s.mol_id]).to(dev)
    nf = bg.ndata.pop("h").float().to(dev)
    pe = torch.stack([emb["mat"][idx_of[q]] for q in s.seq_id]).float().to(dev)
    sm = torch.zeros(len(s), max_len, device=dev)
    for j, q in enumerate(s.seq_id):
        sm[j, :seq_len[q]] = 1
    nm = torch.zeros(len(s), max_node, device=dev)
    for j, m in enumerate(s.mol_id):
        nm[j, :graphs[m].num_nodes()] = 1
    return bg, nf, pe, sm, nm

@torch.no_grad()
def score(model, idx):
    model.eval()
    out = np.zeros(len(idx), dtype=np.float32)
    k = 0
    for sel in batches(idx, a.batch, False):
        bg, nf, pe, sm, nm = make_batch(sel)
        lg = model(bg, nf, add_feats=pe, seq_mask=sm, node_mask=nm, device=dev)
        v = torch.sigmoid(lg).squeeze(-1).float().cpu().numpy()
        out[k:k + len(sel)] = v; k += len(sel)
    return out

def marg(ytr, rtr, ctr, rte, cte):
    g = ytr.mean()
    pr = pd.Series(ytr).groupby(pd.Series(rtr)).mean()
    pc = pd.Series(ytr).groupby(pd.Series(ctr)).mean()
    return (pd.Series(rte).map(pr).fillna(g).values *
            pd.Series(cte).map(pc).fillna(g).values)

labels = [s for s in a.labels.split(",") if s]
seeds = [int(s) for s in a.seeds.split(",") if s]
want_folds = None if a.folds == "all" else {int(s) for s in a.folds.split(",")}

rows = []
if os.path.exists(a.out):
    rows = pd.read_csv(a.out).to_dict("records")
    print("resuming, %d folds already present" % len(rows), flush=True)
done = {(r["label"], r["seed"], r["fold"]) for r in rows}

X = np.zeros((len(sub), 1))
t0 = time.time()
for lab in labels:
    y = LAB[lab]
    for seed in seeds:
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, rid)
        for f, (tr, te) in enumerate(cv):
            if want_folds is not None and f not in want_folds: continue
            if (lab, seed, f) in done: continue
            tr = tr[ok[tr]]; te = te[ok[te]]
            if y[te].sum() < 1 or (y[te] == 0).sum() < 1: continue
            gss = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=seed)
            itr, iva = next(gss.split(tr, y[tr], rid[tr]))
            tr_i, va_i = tr[itr], tr[iva]

            model = new_model(seed * 100 + f)
            opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"],
                                   weight_decay=cfg["weight_decay"])
            lossf = nn.BCEWithLogitsLoss(reduction="none")
            rng = np.random.RandomState(seed * 100 + f)
            curve = []
            best, best_state, bad, ep_used = -1.0, None, 0, 0
            te0 = time.time()
            for ep in range(a.max_epochs):
                model.train()
                last_loss = float("nan")
                for sel in batches(tr_i, a.batch, True, rng):
                    if len(sel) == 1: continue
                    bg, nf, pe, sm, nm = make_batch(sel)
                    lg = model(bg, nf, add_feats=pe, seq_mask=sm, node_mask=nm, device=dev)
                    yt = torch.tensor(y[sel], dtype=torch.float32, device=dev).unsqueeze(-1)
                    loss = lossf(lg, yt).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
                    last_loss = loss.item()
                vs = score(model, va_i)
                v = roc_auc_score(y[va_i], vs) if len(set(y[va_i])) > 1 else 0.5
                ep_used = ep + 1
                curve.append((ep + 1, last_loss, v))
                if ep == 0 or (ep + 1) % 10 == 0:
                    print("    ep %3d  loss %.4f  val AUROC %.4f  (best %.4f)"
                          % (ep + 1, last_loss, v, max(best, v)), flush=True)
                if v > best:
                    best, bad = v, 0
                    best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= a.patience: break
            if best_state is not None:
                model.load_state_dict(best_state)
            pp = score(model, te)
            nul = marg(y[tr], rid[tr], cid[tr], rid[te], cid[te])
            r = dict(label=lab, split="by_receptor", seed=seed, fold=f, n=len(te),
                     epochs=ep_used, val_auroc=best,
                     auroc_molor_rt=roc_auc_score(y[te], pp),
                     auroc_null=roc_auc_score(y[te], nul),
                     ap_molor_rt=average_precision_score(y[te], pp),
                     ap_null=average_precision_score(y[te], nul),
                     fold_min=(time.time() - te0) / 60)
            r["d_auroc"] = r["auroc_molor_rt"] - r["auroc_null"]
            r["d_ap"] = r["ap_molor_rt"] - r["ap_null"]
            rows.append(r)
            pd.DataFrame(rows).to_csv(a.out, index=False)
            pd.DataFrame(curve, columns=["epoch", "train_loss", "val_auroc"]).to_csv(
                "curve_%s_s%d_f%d.csv" % (lab, seed, f), index=False)
            print("%s seed %-4d fold %d  ep %3d  val %.3f  MolOR-rt %.3f  null %.3f  "
                  "d %+.3f  (%.1f min this fold, %.0f min total)"
                  % (lab, seed, f, ep_used, best, r["auroc_molor_rt"], r["auroc_null"],
                     r["d_auroc"], r["fold_min"], (time.time() - t0) / 60), flush=True)
            del model, best_state
            if dev.type == "cuda": torch.cuda.empty_cache()

if rows:
    D = pd.DataFrame(rows)
    print("\n=== means ===")
    print(D.groupby("label")[["auroc_molor_rt", "auroc_null", "d_auroc",
                              "ap_molor_rt", "ap_null", "d_ap", "epochs",
                              "fold_min"]].mean().round(4).to_string())
