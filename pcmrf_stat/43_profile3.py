"""Third pass. The real bottleneck is in MolORPredictor.forward:

    graphs = dgl.unbatch(bg)
    batch_node_feats = torch.zeros((len(graphs), max_node_len, D))   # no device -> CPU
    for i in range(len(graphs)):
        batch_node_feats[i][:n] = node_feats[c:c+n]                  # GPU -> CPU, 128 times
    batch_node_feats = batch_node_feats.to(device)

That is 128 device-to-host copies per forward, and the same again in backward
because the assignment is on the autograd graph. This replaces the loop with a
single scatter on the GPU. Same values, no unbatch, no host round trip.

Equivalence against the authors' forward is checked before anything is timed.
"""
import os, sys, json, time, math, argparse, numpy as np, pandas as pd, torch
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
print("torch", torch.__version__, "| load", os.getloadavg(), flush=True)

df = pd.read_csv(a.pairs, sep=";")
df["r"] = df.seq_id.str.replace("s_", "", regex=False).astype(int)
df["c"] = df.mol_id.str.replace("m_", "", regex=False).astype(int)
z = np.load(a.bundle, allow_pickle=True)
rid, cid, y = z["rid"], z["cid"], z["y_off"]
key = {(r, c): i for i, (r, c) in enumerate(zip(df.r, df.c))}
sub = df.iloc[[key[(r, c)] for r, c in zip(rid, cid)]].reset_index(drop=True)
MAXLEN = int(df["mutated_Sequence"].str.len().max())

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
EMB = emb["mat"].to(dev)
SMASK = torch.zeros(len(emb["ids"]), MAXLEN, device=dev)
for q, i in idx_of.items():
    if q in seq_len: SMASK[i, :seq_len[q]] = 1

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
    """authors' cross-attention, ReLU kept, scale as a python float,
    masked assignment replaced by a multiply"""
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
    """replace the per-graph CPU loop with one GPU scatter"""
    def fwd(bg, feats, add_feats=None, seq_mask=None, node_mask=None, device=None, edge_feats=None):
        node_feats = model.gnn(bg, feats)
        nn_per = bg.batch_num_nodes()                       # (B,) on device
        B = nn_per.numel()
        D = node_feats.shape[1]
        offs = torch.cat([nn_per.new_zeros(1), nn_per.cumsum(0)[:-1]])
        gid = torch.repeat_interleave(torch.arange(B, device=node_feats.device), nn_per)
        pos = torch.arange(node_feats.shape[0], device=node_feats.device) - torch.repeat_interleave(offs, nn_per)
        bnf = node_feats.new_zeros((B, model.max_node_len, D))
        bnf = bnf.index_put((gid, pos), node_feats)
        add_feats = model.prot_norm(add_feats)
        bnf = model.mol_norm(bnf)
        gf = model.cross_attn(add_feats, bnf, seq_mask, node_mask)
        return model.predict(model.feat_norm(gf))
    model.forward = fwd
    return model

def make(sel):
    s = sub.iloc[sel]
    bg = dgl.batch([GRAPH[m] for m in s.mol_id])
    nf = bg.ndata['h'].float()
    ix = SEQIX[torch.as_tensor(sel, device=dev)]
    return bg, nf, EMB[ix].float(), SMASK[ix], torch.stack([NMASK[m] for m in s.mol_id])

# ---------------- equivalence ----------------
torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(0); m0 = model_for().eval()
sd = {k: v.clone() for k, v in m0.state_dict().items()}
torch.manual_seed(0); m1 = model_for().eval(); m1.load_state_dict(sd)
m1 = patch_forward(patch_attn(m1))
sel = np.arange(0, 64)
with torch.no_grad():
    b = make(sel); o0 = m0(b[0], b[1].clone(), add_feats=b[2], seq_mask=b[3], node_mask=b[4], device=dev)
    b = make(sel); o1 = m1(b[0], b[1].clone(), add_feats=b[2], seq_mask=b[3], node_mask=b[4], device=dev)
d = (o0 - o1).abs().max().item(); rel = d / max(o0.abs().max().item(), 1e-12)
print("\npatched vs authors' forward: max abs diff %.3e (rel %.3e)  %s"
      % (d, rel, "OK" if rel < 1e-4 else "*** MISMATCH, do not use ***"), flush=True)
del m0, m1; torch.cuda.empty_cache()

# ---------------- timing ----------------
def run(label, tf32, attnfix, fwdfix, reps):
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    torch.manual_seed(0); model = model_for()
    if attnfix: model = patch_attn(model)
    if fwdfix: model = patch_forward(model)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"]); lossf = nn.BCEWithLogitsLoss()
    def step(s):
        bg, nf, pe, sm, nm = make(s)
        lg = model(bg, nf, add_feats=pe, seq_mask=sm, node_mask=nm, device=dev)
        l = lossf(lg, torch.tensor(y[s], dtype=torch.float32, device=dev).unsqueeze(-1))
        opt.zero_grad(); l.backward(); opt.step()
    sel_all = [np.arange(i * a.batch, (i + 1) * a.batch) for i in range(reps + 2)]
    for s in sel_all[:2]: step(s)
    torch.cuda.synchronize(); t = time.time()
    for s in sel_all[2:]: step(s)
    torch.cuda.synchronize()
    ms = (time.time() - t) / reps * 1000
    nb = int(np.ceil(19586 / a.batch))
    print("  %-44s %8.1f ms/batch -> %5.1f min/epoch, %4.1f h/fold at 50 ep"
          % (label, ms, ms * nb / 60000, ms * nb * 50 / 3.6e6), flush=True)
    del model, opt; torch.cuda.empty_cache()
    return ms

print("\n=== full training step, batch %d ===" % a.batch, flush=True)
base = run("authors' code (gpu data, fp32)", False, False, False, a.reps)
for lbl, tf, af, ff in [("+ tf32 + attention fix", True, True, False),
                        ("+ tf32 + attention fix + scatter fix", True, True, True),
                        ("scatter fix only, fp32", False, False, True)]:
    ms = run(lbl, tf, af, ff, a.reps)
    print("      %.1fx vs authors' code" % (base / ms), flush=True)
