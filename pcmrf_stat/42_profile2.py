"""Second profile pass: the data path is already fixed (ESM resident on the GPU),
so this isolates what backward is spending 13 s/batch on.

Four switches, each cheap and each independently defensible:
  tf32   torch 2.x disables TF32 matmul by default; the 3090 has it
  amp    bf16 autocast
  mask   the authors' forward does  t[seq_mask == 0] = 0  twice, an in-place
         boolean index_put_ on a grad-requiring tensor, which forces a
         device-host sync each call; multiplying by the mask is equivalent
  seq    pad to the longest sequence actually in our 699 receptors, not 370

Run this on an IDLE machine. The first pass was taken at load average 14.3
and its backward figure cannot be attributed.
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
print("torch", torch.__version__, "| threads", torch.get_num_threads(),
      "| cpus", os.cpu_count(), "| load", os.getloadavg(), flush=True)

df = pd.read_csv(a.pairs, sep=";")
df["r"] = df.seq_id.str.replace("s_", "", regex=False).astype(int)
df["c"] = df.mol_id.str.replace("m_", "", regex=False).astype(int)
z = np.load(a.bundle, allow_pickle=True)
rid, cid, y = z["rid"], z["cid"], z["y_off"]
key = {(r, c): i for i, (r, c) in enumerate(zip(df.r, df.c))}
sub = df.iloc[[key[(r, c)] for r, c in zip(rid, cid)]].reset_index(drop=True)

GLOBAL_LEN = int(df["mutated_Sequence"].str.len().max())
SUBSET_LEN = int(sub["mutated_Sequence"].str.len().max())
print("max sequence length: all pairs %d, our subset %d" % (GLOBAL_LEN, SUBSET_LEN), flush=True)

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

GRAPH = {m: g.to(dev) for m, g in graphs.items()}
NMASK = {}
for m, g in graphs.items():
    v = torch.zeros(max_node, device=dev); v[:g.num_nodes()] = 1
    NMASK[m] = v
SEQIX = torch.tensor([idx_of[q] for q in sub.seq_id], device=dev)

def build(seq_cap):
    EMB = emb["mat"][:, :seq_cap, :].contiguous().to(dev)
    SM = torch.zeros(len(emb["ids"]), seq_cap, device=dev)
    for q, i in idx_of.items():
        if q in seq_len: SM[i, :min(seq_len[q], seq_cap)] = 1
    return EMB, SM

def model_for(seq_cap):
    return MolORPredictor(
        in_feats=featz.feat_size(),
        hidden_feats=[cfg["gnn_hidden_feats"]] * cfg["num_gnn_layers"],
        activation=[F.relu] * cfg["num_gnn_layers"],
        add_feats=1280, prot_feats=1280, gnn_attended_feats=None,
        residual=[cfg["residual"]] * cfg["num_gnn_layers"],
        mol2_prot=True, max_seq_len=seq_cap, max_node_len=max_node,
        batchnorm=[cfg["batchnorm"]] * cfg["num_gnn_layers"],
        dropout=[cfg["dropout"]] * cfg["num_gnn_layers"],
        predictor_hidden_feats=cfg["predictor_hidden_feats"],
        predictor_dropout=cfg["dropout"], n_tasks=1).to(dev)

def patch_mask(model):
    """Faithful reimplementation of OdorantReceptorCrossAttention.forward with
    two mechanical changes and NO change to the mathematics:
      1. the attention keeps the authors' ReLU (NOT softmax) - torch's
         scaled_dot_product_attention would silently swap in softmax
      2. the 1/sqrt(d_k) scale is a Python float instead of a freshly built
         CPU tensor, which was forcing a host-to-device sync twice per forward
      3. t[mask == 0] = 0 becomes t * mask, removing two in-place boolean
         index_put_ calls on grad-requiring tensors
    """
    ca = model.cross_attn
    import math
    def attn(q, k, v, scale):
        s = torch.matmul(q, k.transpose(-2, -1)) * scale
        return torch.matmul(torch.relu(s), v)
    def fwd(tensor1, tensor2, seq_mask, node_mask):
        tensor1 = tensor1 * seq_mask[:, :, None]
        q1 = ca.query_transform_tensor1(tensor1)
        k1 = ca.key_transform_tensor1(tensor1)
        v1 = ca.value_transform_tensor1(tensor1)
        q2 = ca.query_transform_tensor2(tensor2)
        k2 = ca.key_transform_tensor2(tensor2)
        v2 = ca.value_transform_tensor2(tensor2)
        av1 = attn(q1, k2, v2, 1.0 / math.sqrt(q1.size(-1)))
        av2 = attn(q2, k1, v1, 1.0 / math.sqrt(q2.size(-1)))
        f1 = ca.linear1(av1).squeeze(-1) * seq_mask
        f2 = ca.linear2(av2).squeeze(-1) * node_mask
        pv = torch.einsum('ijk,ik->ij', tensor1.transpose(1, 2), f1)
        mv = torch.einsum('ijk,ik->ij', tensor2.transpose(1, 2), f2)
        return torch.cat((pv, mv), dim=1)
    ca.forward = fwd
    return model

def run(label, seq_cap, tf32, amp, maskfix, reps):
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    EMB, SM = build(seq_cap)
    model = model_for(seq_cap)
    if maskfix: model = patch_mask(model)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    lossf = nn.BCEWithLogitsLoss()
    def step(sel):
        s = sub.iloc[sel]
        bg = dgl.batch([GRAPH[m] for m in s.mol_id])
        nf = bg.ndata.pop("h").float()
        ix = SEQIX[torch.as_tensor(sel, device=dev)]
        pe = EMB[ix].float(); sm = SM[ix]
        nm = torch.stack([NMASK[m] for m in s.mol_id])
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if amp else torch.autocast("cuda", enabled=False)
        with ctx:
            lg = model(bg, nf, add_feats=pe, seq_mask=sm, node_mask=nm, device=dev)
            l = lossf(lg.float(), torch.tensor(y[sel], dtype=torch.float32, device=dev).unsqueeze(-1))
        opt.zero_grad(); l.backward(); opt.step()
    sel_all = [np.arange(i * a.batch, (i + 1) * a.batch) for i in range(reps + 2)]
    for s in sel_all[:2]: step(s)
    torch.cuda.synchronize(); t = time.time()
    for s in sel_all[2:]: step(s)
    torch.cuda.synchronize()
    ms = (time.time() - t) / reps * 1000
    nb = int(np.ceil(19586 / a.batch))
    print("  %-46s %8.1f ms/batch  -> %6.1f min/epoch" % (label, ms, ms * nb / 60000), flush=True)
    del model, opt, EMB, SM; torch.cuda.empty_cache()
    return ms


# ---- equivalence check: the patched forward must reproduce the authors' output ----
def verify():
    torch.backends.cuda.matmul.allow_tf32 = False
    EMB, SM = build(GLOBAL_LEN)
    torch.manual_seed(0); m0 = model_for(GLOBAL_LEN).eval()
    sd = {k: v.clone() for k, v in m0.state_dict().items()}
    torch.manual_seed(0); m1 = model_for(GLOBAL_LEN).eval(); m1.load_state_dict(sd)
    m1 = patch_mask(m1)
    sel = np.arange(0, 64)
    s = sub.iloc[sel]
    bg = dgl.batch([GRAPH[mm] for mm in s.mol_id])
    nf = bg.ndata['h'].float()
    ix = SEQIX[torch.as_tensor(sel, device=dev)]
    pe = EMB[ix].float(); sm = SM[ix]
    nm = torch.stack([NMASK[mm] for mm in s.mol_id])
    with torch.no_grad():
        a0 = m0(dgl.batch([GRAPH[mm] for mm in s.mol_id]), nf.clone(),
                add_feats=pe, seq_mask=sm, node_mask=nm, device=dev)
        a1 = m1(dgl.batch([GRAPH[mm] for mm in s.mol_id]), nf.clone(),
                add_feats=pe, seq_mask=sm, node_mask=nm, device=dev)
    d = (a0 - a1).abs().max().item()
    rel = d / max(a0.abs().max().item(), 1e-12)
    print("patched forward vs authors' forward: max abs diff %.3e (rel %.3e)  %s"
          % (d, rel, "OK" if rel < 1e-4 else "*** MISMATCH, do not use ***"), flush=True)
    del m0, m1, EMB, SM; torch.cuda.empty_cache()
    return rel < 1e-4

print("", flush=True)
EQ = verify()
print("\n=== full training step, batch %d ===" % a.batch, flush=True)
base = run("baseline (gpu data, fp32, authors' mask)", GLOBAL_LEN, False, False, False, a.reps)
for lbl, cap, tf, am, mf in [
        ("+ tf32",                      GLOBAL_LEN, True,  False, False),
        ("+ tf32 + mask fix",           GLOBAL_LEN, True,  False, True),
        ("+ tf32 + mask fix + bf16 amp", GLOBAL_LEN, True, True,  True),
        ("+ all + sequence cap",        SUBSET_LEN, True,  True,  True)]:
    ms = run(lbl, cap, tf, am, mf, a.reps)
    print("      %.1fx vs baseline" % (base / ms), flush=True)
