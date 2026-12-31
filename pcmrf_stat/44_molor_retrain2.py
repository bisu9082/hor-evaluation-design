"""daejangeum item C-2, layer two: MolOR retrained under OUR folds.

Layer one scored the authors' published checkpoint, fitted on M2OR, which may
have seen our evaluation pairs. Here the architecture is held fixed and only
the weights change: they are fitted from scratch on each training fold, so the
evaluation fold is unseen by construction.

Architecture, optimiser and early stopping follow MolOR_canonical.json
unchanged, in fp32. No TF32, no AMP: the scatter fix below makes the run cheap
enough that no precision trade is needed, so layer one and layer two differ in
weights alone.

Two mechanical rewrites of the reference implementation, both verified at
startup to reproduce the authors' forward exactly (printed as max abs diff):
  1. the per-graph CPU loop that builds the padded node tensor becomes a single
     GPU scatter. The original allocated that tensor on the host and filled it
     one graph at a time, which is 128 device-to-host copies per forward and
     the same again in backward: measured at 97% of step time.
  2. in the cross-attention, the 1/sqrt(d_k) scale becomes a python float
     instead of a freshly built CPU tensor (two host syncs per forward) and the
     in-place boolean masking becomes a multiply. The authors' ReLU attention
     is kept; torch's scaled_dot_product_attention would substitute softmax.

ESM-650M is a frozen input in MolOR, so the cached per-residue tensor from
stage one is reused and held on the GPU. No ESM recompute.

Trained UNWEIGHTED, matching the authors' default checkpoint (molor.pth); the
like-for-like layer-one comparator is therefore the unweighted checkpoint.

Writes, per fold: the metric row, the per-epoch validation curve, and the
per-pair test scores. Scores are what make later questions answerable without
re-running, so they are never dropped.
"""
import os, sys, json, time, math, argparse, numpy as np, pandas as pd, torch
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
ap.add_argument("--scores", default="molor_retrain_scores.npz")
ap.add_argument("--labels", default="ec50_OFF,ec50_ON")
ap.add_argument("--seeds", default="42,0,1,7,2025")
ap.add_argument("--folds", default="all")
ap.add_argument("--max-epochs", type=int, default=300)
ap.add_argument("--patience", type=int, default=30)
ap.add_argument("--batch", type=int, default=128)
a = ap.parse_args()
sys.path.insert(0, os.path.abspath(a.repo))

from dgllife.utils import SMILESToBigraph, CanonicalAtomFeaturizer
from gcn_or_predictor import MolORPredictor
import dgl

dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = False      # fp32 throughout, by choice
torch.backends.cudnn.allow_tf32 = False
print("torch %s | %s | fp32, no amp" % (torch.__version__, torch.cuda.get_device_name(0)), flush=True)

df = pd.read_csv(a.pairs, sep=";")
df["r"] = df.seq_id.str.replace("s_", "", regex=False).astype(int)
df["c"] = df.mol_id.str.replace("m_", "", regex=False).astype(int)
MAXLEN = int(df["mutated_Sequence"].str.len().max())
z = np.load(a.bundle, allow_pickle=True)
rid, cid = z["rid"], z["cid"]
LAB = {"ec50_OFF": z["y_off"], "ec50_ON": z["y_on"]}
key = {(r, c): i for i, (r, c) in enumerate(zip(df.r, df.c))}
sub = df.iloc[[key[(r, c)] for r, c in zip(rid, cid)]].reset_index(drop=True)
print("subset %d pairs, %d receptors, %d compounds"
      % (len(sub), sub.r.nunique(), sub.c.nunique()), flush=True)

if not os.path.exists(a.esm_cache):
    sys.exit("ESM cache %s not found; this script never recomputes embeddings." % a.esm_cache)
emb = torch.load(a.esm_cache, map_location="cpu")
idx_of = {s: i for i, s in enumerate(emb["ids"])}
seq_len = dict(zip(df.seq_id, df["mutated_Sequence"].str.len()))
featz = CanonicalAtomFeaturizer()
s2g = SMILESToBigraph(add_self_loop=True, node_featurizer=featz)
graphs = {}
for r in df.drop_duplicates("mol_id")[["mol_id", "canonicalSMILES"]].itertuples():
    g = s2g(r.canonicalSMILES)
    if g is not None: graphs[r.mol_id] = g
max_node = max(g.num_nodes() for g in graphs.values())
ok = sub.mol_id.isin(graphs).values
cfg = json.load(open(os.path.join(a.repo, "data/configures/M2OR_Pairs/MolOR_canonical.json")))

GRAPH = {m: g.to(dev) for m, g in graphs.items()}
NMASK = {}
for m, g in graphs.items():
    v = torch.zeros(max_node, device=dev); v[:g.num_nodes()] = 1
    NMASK[m] = v
SEQIX = torch.tensor([idx_of[q] for q in sub.seq_id], device=dev)
EMB = emb["mat"].to(dev)
SMASK = torch.zeros(len(emb["ids"]), MAXLEN, device=dev)
for q, i in idx_of.items():
    if q in seq_len: SMASK[i, :seq_len[q]] = 1
print("esm cache on gpu %.2f GB" % (EMB.element_size() * EMB.nelement() / 1e9), flush=True)

def model_for():
    return MolORPredictor(
        in_feats=featz.feat_size(),
        hidden_feats=[cfg["gnn_hidden_feats"]] * cfg["num_gnn_layers"],
        activation=[F.relu] * cfg["num_gnn_layers"],
        add_feats=1280, prot_feats=1280, gnn_attended_feats=None,
        residual=[cfg["residual"]] * cfg["num_gnn_layers"],
        mol2_prot=True, max_seq_len=MAXLEN, max_node_len=max_node,
        batchnorm=[cfg["batchnorm"]] * cfg["num_gnn_layers"],
        dropout=[cfg["dropout"]] * cfg["num_gnn_layers"],
        predictor_hidden_feats=cfg["predictor_hidden_feats"],
        predictor_dropout=cfg["dropout"], n_tasks=1).to(dev)

def patch_attn(model):
    ca = model.cross_attn
    def attn(q, k, v, scale):
        return torch.matmul(torch.relu(torch.matmul(q, k.transpose(-2, -1)) * scale), v)
    def fwd(t1, t2, seq_mask, node_mask):
        t1 = t1 * seq_mask[:, :, None]
        q1, k1, v1 = ca.query_transform_tensor1(t1), ca.key_transform_tensor1(t1), ca.value_transform_tensor1(t1)
        q2, k2, v2 = ca.query_transform_tensor2(t2), ca.key_transform_tensor2(t2), ca.value_transform_tensor2(t2)
        av1 = attn(q1, k2, v2, 1.0 / math.sqrt(q1.size(-1)))
        av2 = attn(q2, k1, v1, 1.0 / math.sqrt(q2.size(-1)))
        f1 = ca.linear1(av1).squeeze(-1) * seq_mask
        f2 = ca.linear2(av2).squeeze(-1) * node_mask
        pv = torch.einsum('ijk,ik->ij', t1.transpose(1, 2), f1)
        mv = torch.einsum('ijk,ik->ij', t2.transpose(1, 2), f2)
        return torch.cat((pv, mv), dim=1)
    ca.forward = fwd
    return model

def patch_forward(model):
    def fwd(bg, feats, add_feats=None, seq_mask=None, node_mask=None, device=None, edge_feats=None):
        nfe = model.gnn(bg, feats)
        npg = bg.batch_num_nodes(); B = npg.numel()
        offs = torch.cat([npg.new_zeros(1), npg.cumsum(0)[:-1]])
        gid = torch.repeat_interleave(torch.arange(B, device=nfe.device), npg)
        pos = torch.arange(nfe.shape[0], device=nfe.device) - torch.repeat_interleave(offs, npg)
        bnf = nfe.new_zeros((B, model.max_node_len, nfe.shape[1])).index_put((gid, pos), nfe)
        gf = model.cross_attn(model.prot_norm(add_feats), model.mol_norm(bnf), seq_mask, node_mask)
        return model.predict(model.feat_norm(gf))
    model.forward = fwd
    return model

def make(sel):
    s = sub.iloc[sel]
    bg = dgl.batch([GRAPH[m] for m in s.mol_id])
    nf = bg.ndata['h'].float()
    ix = SEQIX[torch.as_tensor(np.asarray(sel), device=dev)]
    return bg, nf, EMB[ix].float(), SMASK[ix], torch.stack([NMASK[m] for m in s.mol_id])

# ---- the architecture claim, checked in code rather than by eye ----
torch.manual_seed(0); _m0 = model_for().eval()
_sd = {k: v.clone() for k, v in _m0.state_dict().items()}
torch.manual_seed(0); _m1 = model_for().eval(); _m1.load_state_dict(_sd)
_m1 = patch_forward(patch_attn(_m1))
_s = np.arange(0, 64)
with torch.no_grad():
    b = make(_s); _o0 = _m0(b[0], b[1].clone(), add_feats=b[2], seq_mask=b[3], node_mask=b[4], device=dev)
    b = make(_s); _o1 = _m1(b[0], b[1].clone(), add_feats=b[2], seq_mask=b[3], node_mask=b[4], device=dev)
_d = (_o0 - _o1).abs().max().item(); _rel = _d / max(_o0.abs().max().item(), 1e-12)
print("patched forward vs authors' forward: max abs diff %.3e (rel %.3e)" % (_d, _rel), flush=True)
if _rel >= 1e-4:
    sys.exit("architecture mismatch; refusing to train")
del _m0, _m1; torch.cuda.empty_cache()

def marg(ytr, rtr, ctr, rte, cte):
    g = ytr.mean()
    pr = pd.Series(ytr).groupby(pd.Series(rtr)).mean()
    pc = pd.Series(ytr).groupby(pd.Series(ctr)).mean()
    return (pd.Series(rte).map(pr).fillna(g).values *
            pd.Series(cte).map(pc).fillna(g).values)

@torch.no_grad()
def score(model, idx):
    model.eval(); out = np.zeros(len(idx), dtype=np.float32); k = 0
    for i in range(0, len(idx), a.batch):
        sel = idx[i:i + a.batch]
        bg, nf, pe, sm, nm = make(sel)
        v = torch.sigmoid(model(bg, nf, add_feats=pe, seq_mask=sm, node_mask=nm, device=dev))
        out[k:k + len(sel)] = v.squeeze(-1).float().cpu().numpy(); k += len(sel)
    return out

labels = [s for s in a.labels.split(",") if s]
seeds = [int(s) for s in a.seeds.split(",") if s]
want = None if a.folds == "all" else {int(s) for s in a.folds.split(",")}
rows = pd.read_csv(a.out).to_dict("records") if os.path.exists(a.out) else []
done = {(r["label"], r["seed"], r["fold"]) for r in rows}
SC = dict(np.load(a.scores)) if os.path.exists(a.scores) else {}
X = np.zeros((len(sub), 1)); t0 = time.time()

for lab in labels:
    y = LAB[lab]
    for seed in seeds:
        for f, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, rid)):
            if want is not None and f not in want: continue
            if (lab, seed, f) in done: continue
            tr = tr[ok[tr]]; te = te[ok[te]]
            if y[te].sum() < 1 or (y[te] == 0).sum() < 1: continue
            itr, iva = next(GroupShuffleSplit(1, test_size=0.1, random_state=seed).split(tr, y[tr], rid[tr]))
            tr_i, va_i = tr[itr], tr[iva]
            torch.manual_seed(seed * 100 + f); np.random.seed(seed * 100 + f)
            model = patch_forward(patch_attn(model_for()))
            opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
            lossf = nn.BCEWithLogitsLoss()
            rng = np.random.RandomState(seed * 100 + f)
            best, best_state, bad, curve = -1.0, None, 0, []
            te0 = time.time()
            for ep in range(a.max_epochs):
                model.train(); last = float("nan")
                order = tr_i[rng.permutation(len(tr_i))]
                for i in range(0, len(order), a.batch):
                    sel = order[i:i + a.batch]
                    if len(sel) == 1: continue
                    bg, nf, pe, sm, nm = make(sel)
                    lg = model(bg, nf, add_feats=pe, seq_mask=sm, node_mask=nm, device=dev)
                    l = lossf(lg, torch.tensor(y[sel], dtype=torch.float32, device=dev).unsqueeze(-1))
                    opt.zero_grad(); l.backward(); opt.step(); last = l.item()
                v = roc_auc_score(y[va_i], score(model, va_i)) if len(set(y[va_i])) > 1 else 0.5
                curve.append((ep + 1, last, v))
                if ep == 0 or (ep + 1) % 20 == 0:
                    print("    ep %3d  loss %.4f  val %.4f  (best %.4f)" % (ep + 1, last, v, max(best, v)), flush=True)
                if v > best:
                    best, bad = v, 0
                    best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= a.patience: break
            if best_state is not None: model.load_state_dict(best_state)
            pp = score(model, te)
            nul = marg(y[tr], rid[tr], cid[tr], rid[te], cid[te])
            r = dict(label=lab, split="by_receptor", seed=seed, fold=f, n=len(te),
                     epochs=len(curve), val_auroc=best,
                     auroc_molor_rt=roc_auc_score(y[te], pp), auroc_null=roc_auc_score(y[te], nul),
                     ap_molor_rt=average_precision_score(y[te], pp),
                     ap_null=average_precision_score(y[te], nul),
                     fold_min=(time.time() - te0) / 60)
            r["d_auroc"] = r["auroc_molor_rt"] - r["auroc_null"]
            r["d_ap"] = r["ap_molor_rt"] - r["ap_null"]
            rows.append(r); pd.DataFrame(rows).to_csv(a.out, index=False)
            tag = "%s_s%d_f%d" % (lab, seed, f)
            SC[tag + "_idx"] = te.astype(np.int32)
            SC[tag + "_score"] = pp.astype(np.float32)
            SC[tag + "_null"] = nul.astype(np.float32)
            np.savez_compressed(a.scores, **SC)
            pd.DataFrame(curve, columns=["epoch", "train_loss", "val_auroc"]).to_csv("curve_%s.csv" % tag, index=False)
            print("%s seed %-4d fold %d  ep %3d  val %.3f  MolOR-rt %.3f  null %.3f  d %+.3f  "
                  "(%.1f min, %.0f min total)" % (lab, seed, f, len(curve), best, r["auroc_molor_rt"],
                  r["auroc_null"], r["d_auroc"], r["fold_min"], (time.time() - t0) / 60), flush=True)
            del model, best_state, opt; torch.cuda.empty_cache()

if rows:
    D = pd.DataFrame(rows)
    print("\n=== means ===")
    print(D.groupby("label")[["auroc_molor_rt", "auroc_null", "d_auroc", "ap_molor_rt",
                              "ap_null", "d_ap", "epochs", "fold_min"]].mean().round(4).to_string())
