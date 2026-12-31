"""Where the 26 min/epoch goes. Times data assembly, forward and backward
separately, then the same with the ESM cache resident on the GPU.

Reads nothing new: same subset, same model, same batch size as 40_molor_retrain.py.
Runs ~2-3 min. Prints per-batch milliseconds and the epoch time each variant implies.
"""
import os, sys, json, time, argparse, numpy as np, pandas as pd, torch
import torch.nn as nn, torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="olfaction")
ap.add_argument("--pairs", default="c2_pairs_ec50_OFF.csv")
ap.add_argument("--bundle", default="pcmrf_bundle.npz")
ap.add_argument("--esm-cache", default="c2_esm650m_per_residue.pt")
ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--reps", type=int, default=8)
a = ap.parse_args()
sys.path.insert(0, os.path.abspath(a.repo))

from dgllife.utils import SMILESToBigraph, CanonicalAtomFeaturizer
from gcn_or_predictor import MolORPredictor
import dgl

dev = torch.device("cuda")
print("torch", torch.__version__, "| cuda", torch.version.cuda,
      "| threads", torch.get_num_threads(), "| cpus", os.cpu_count(), flush=True)

df = pd.read_csv(a.pairs, sep=";")
df["r"] = df.seq_id.str.replace("s_", "", regex=False).astype(int)
df["c"] = df.mol_id.str.replace("m_", "", regex=False).astype(int)
max_len = int(df["mutated_Sequence"].str.len().max())
z = np.load(a.bundle, allow_pickle=True)
rid, cid, y = z["rid"], z["cid"], z["y_off"]
key = {(r, c): i for i, (r, c) in enumerate(zip(df.r, df.c))}
sub = df.iloc[[key[(r, c)] for r, c in zip(rid, cid)]].reset_index(drop=True)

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
cfg = json.load(open(os.path.join(a.repo, "data/configures/M2OR_Pairs/MolOR_canonical.json")))

model = MolORPredictor(
    in_feats=featz.feat_size(),
    hidden_feats=[cfg["gnn_hidden_feats"]] * cfg["num_gnn_layers"],
    activation=[F.relu] * cfg["num_gnn_layers"],
    add_feats=1280, prot_feats=1280, gnn_attended_feats=None,
    residual=[cfg["residual"]] * cfg["num_gnn_layers"],
    mol2_prot=True, max_seq_len=max_len, max_node_len=max_node,
    batchnorm=[cfg["batchnorm"]] * cfg["num_gnn_layers"],
    dropout=[cfg["dropout"]] * cfg["num_gnn_layers"],
    predictor_hidden_feats=cfg["predictor_hidden_feats"],
    predictor_dropout=cfg["dropout"], n_tasks=1).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
lossf = nn.BCEWithLogitsLoss()

# ---- variant A: current code, ESM assembled on the CPU every batch
def make_cpu(sel):
    s = sub.iloc[sel]
    bg = dgl.batch([graphs[m] for m in s.mol_id]).to(dev)
    nf = bg.ndata.pop("h").float().to(dev)
    pe = torch.stack([emb["mat"][idx_of[q]] for q in s.seq_id]).float().to(dev)
    sm = torch.zeros(len(s), max_len, device=dev)
    for j, q in enumerate(s.seq_id): sm[j, :seq_len[q]] = 1
    nm = torch.zeros(len(s), max_node, device=dev)
    for j, m in enumerate(s.mol_id): nm[j, :graphs[m].num_nodes()] = 1
    return bg, nf, pe, sm, nm

# ---- variant B: ESM resident on the GPU, masks precomputed, graphs pre-moved
print("moving the ESM cache to the GPU ...", flush=True)
EMB = emb["mat"].to(dev)                      # half, ~1.0 GB
SEQIX = torch.tensor([idx_of[q] for q in sub.seq_id], device=dev)
SMASK = torch.zeros(len(emb["ids"]), max_len, device=dev)
for q, i in idx_of.items():
    if q in seq_len: SMASK[i, :seq_len[q]] = 1
GRAPH = {m: g.to(dev) for m, g in graphs.items()}
NMASK_OF = {}
for m, g in graphs.items():
    v = torch.zeros(max_node, device=dev); v[:g.num_nodes()] = 1
    NMASK_OF[m] = v
print("gpu mem after cache %.2f GB" % (torch.cuda.memory_allocated() / 1e9), flush=True)

def make_gpu(sel):
    s = sub.iloc[sel]
    bg = dgl.batch([GRAPH[m] for m in s.mol_id])
    nf = bg.ndata.pop("h").float()
    ix = SEQIX[torch.as_tensor(sel, device=dev)]
    pe = EMB[ix].float()
    sm = SMASK[ix]
    nm = torch.stack([NMASK_OF[m] for m in s.mol_id])
    return bg, nf, pe, sm, nm

def fwd(b):
    bg, nf, pe, sm, nm = b
    return model(bg, nf, add_feats=pe, seq_mask=sm, node_mask=nm, device=dev)

def timeit(label, maker, do_fwd, do_bwd, reps):
    sel_all = [np.arange(i * a.batch, (i + 1) * a.batch) for i in range(reps + 2)]
    for s in sel_all[:2]:                       # warm up
        b = maker(s)
        if do_fwd:
            lg = fwd(b)
            if do_bwd:
                l = lossf(lg, torch.tensor(y[s], dtype=torch.float32, device=dev).unsqueeze(-1))
                opt.zero_grad(); l.backward(); opt.step()
    torch.cuda.synchronize(); t = time.time()
    for s in sel_all[2:]:
        b = maker(s)
        if do_fwd:
            lg = fwd(b)
            if do_bwd:
                l = lossf(lg, torch.tensor(y[s], dtype=torch.float32, device=dev).unsqueeze(-1))
                opt.zero_grad(); l.backward(); opt.step()
    torch.cuda.synchronize()
    ms = (time.time() - t) / reps * 1000
    nb = int(np.ceil(19586 / a.batch))
    print("  %-34s %8.1f ms/batch   -> %6.1f min/epoch" % (label, ms, ms * nb / 60000), flush=True)
    return ms

print("\n=== batch %d, %d reps ===" % (a.batch, a.reps), flush=True)
A1 = timeit("A data only (CPU assembly)", make_cpu, False, False, a.reps)
A2 = timeit("A data + forward", make_cpu, True, False, a.reps)
A3 = timeit("A data + forward + backward", make_cpu, True, True, a.reps)
B1 = timeit("B data only (ESM on GPU)", make_gpu, False, False, a.reps)
B2 = timeit("B data + forward", make_gpu, True, False, a.reps)
B3 = timeit("B data + forward + backward", make_gpu, True, True, a.reps)
print("\nbreakdown, current path: data %.0f%%, forward %.0f%%, backward %.0f%%"
      % (100 * A1 / A3, 100 * (A2 - A1) / A3, 100 * (A3 - A2) / A3))
print("speedup from keeping the ESM cache on the GPU: %.1fx" % (A3 / B3))
print("peak gpu mem %.2f GB" % (torch.cuda.max_memory_allocated() / 1e9))
