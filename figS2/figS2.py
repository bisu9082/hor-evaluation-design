"""Supplementary Figure 2 - the fold generator.

The two panels were panel c of Figure 5. They are reported here because the point they make,
that the split depends on the version of the library that built it, is a property of the
protocol rather than of either model, and because Figure 5 reads better with the two panels
that bear on the inference given the room they need. The data file is Figure 5's, so the two
figures cannot drift apart.
"""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import numpy as np, json
import matplotlib as mpl, matplotlib.pyplot as plt

MM = 1 / 25.4
W, H = 183.0, 64.0
mpl.rcParams.update({
 'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
 'mathtext.fontset': 'custom', 'mathtext.rm': 'Liberation Sans', 'mathtext.it': 'Liberation Sans:italic',
 'mathtext.bf': 'Liberation Sans:bold', 'mathtext.cal': 'Liberation Sans:italic',
 'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.linewidth': 0.5,
 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.0, 'ytick.major.size': 2.0,
 'xtick.labelsize': 6, 'ytick.labelsize': 6, 'axes.labelsize': 7,
 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 300, 'savefig.dpi': 600})
AUTH = '#28658A'; RT = '#444444'; REF = '#A5A5A5'; INK = '#111111'

D = json.load(open(_R+'/fig5/fig5_data.json'))
def rect(x, y, w, h): return [x / W, y / H, w / W, h / H]
fig = plt.figure(figsize=(W * MM, H * MM))

sk = D['sk']
no = np.array(sk['null_old']); nn = np.array(sk['null_new'])
so = np.array(sk['size_old']); sn = np.array(sk['size_new'])

# ---------- a : the null under the two library versions ----------
axA = fig.add_axes(rect(20, 12, 42, 42))
lo = min(no.min(), nn.min()); hi = max(no.max(), nn.max()); pad = (hi - lo) * 0.08
axA.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=REF, lw=0.5, ls=(0, (3, 2)), zorder=1)
axA.plot(no, nn, marker='o', ms=3.2, ls='none', mfc=AUTH, mec=AUTH, mew=0, alpha=0.8, zorder=3)
axA.set_xlim(lo - pad, hi + pad); axA.set_ylim(lo - pad, hi + pad)
axA.set_aspect('equal', adjustable='box')
t = np.round(np.linspace(lo, hi, 3), 2); axA.set_xticks(t); axA.set_yticks(t)
axA.tick_params(labelsize=6, pad=1.5)
axA.set_xlabel('null AUROC, %s' % sk['v_old'], fontsize=7, labelpad=2)
axA.set_ylabel('null AUROC, %s' % sk['v_new'], fontsize=7, labelpad=2)
axA.text(0.04, 0.96, 'max gap\n%.3f' % np.abs(no - nn).max(), transform=axA.transAxes,
         ha='left', va='top', fontsize=6.6, fontweight='bold', color=INK, linespacing=1.2)

# ---------- b : how far each test fold moves ----------
axB = fig.add_axes(rect(80, 12, 98, 42))
d = sn - so; idx = np.arange(len(d))
axB.bar(idx, d, width=0.82, color=[AUTH if i < 25 else RT for i in idx], lw=0)
axB.axhline(0, color=REF, lw=0.5)
axB.set_xlim(-1, len(d)); axB.set_ylim(min(d) * 1.08, max(d) * 1.35)
axB.set_xlabel('fold, 25 under each label', labelpad=2, fontsize=7)
axB.set_ylabel('change in test-fold size (pairs)', labelpad=2, fontsize=7)
axB.tick_params(labelsize=6)
axB.axvline(24.5, color=REF, lw=0.5, ls=(0, (2, 2)))
axB.text(0.24, 0.99, 'ec50 off', transform=axB.transAxes, ha='center', va='top', fontsize=6.4, color=AUTH)
axB.text(0.76, 0.99, 'ec50 on', transform=axB.transAxes, ha='center', va='top', fontsize=6.4, color=RT)

for x, yv, t_ in [(3, 60, 'a'), (66, 60, 'b')]:
    fig.text(x / W, yv / H, t_, fontsize=8, fontweight='bold', va='top', ha='left')
fig.savefig(_R+'/figS2/figS2.pdf'); fig.savefig(_R+'/figS2/figS2.png', dpi=300)
print('saved | folds with a size change: %d of %d | max null gap %.4f'
      % (int((d != 0).sum()), len(d), float(np.abs(no - nn).max())))
