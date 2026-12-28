"""Figure 8: assumed causal structure (DAG). Drawn AFTER the analysis to make identification assumptions explicit;
it was not used to choose the covariates. Output: figures/fig8_dag.png (600 dpi) and .pdf."""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse
FIG = Path(__file__).resolve().parents[1] / "figures"; FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans']})
NAVY, BLUE, ORG, GRY, RED, TXT = '#1B2A49', '#1F5FA8', '#D9822B', '#6B7280', '#B23A48', '#2F3745'
W, H = 5.83, 3.85
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
FS = 7.2
def box(cx, cy, w, h, text, ec, fc='white', ls='-', lw=1.2, fw='normal', col=TXT):
    ax.add_patch(FancyBboxPatch((cx - w/2, cy - h/2), w, h, boxstyle='round,pad=0,rounding_size=0.06', fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(cx, cy, text, fontsize=FS, ha='center', va='center', color=col, fontweight=fw, linespacing=1.25)
    return dict(cx=cx, cy=cy, w=w, h=h)
def edge(n, side, dx=0, dy=0):
    x, y = n['cx'], n['cy']
    if side == 'r': return (x + n['w']/2, y + dy)
    if side == 'l': return (x - n['w']/2, y + dy)
    if side == 't': return (x + dx, y + n['h']/2)
    return (x + dx, y - n['h']/2)
def arrow(p, q, color=NAVY, ls='-', rad=0.0, lw=1.1, both=False):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='<|-|>' if both else '-|>', mutation_scale=8, color=color, lw=lw, ls=ls,
                                 connectionstyle=f'arc3,rad={rad}', shrinkA=0, shrinkB=0))
# nodes
ax.add_patch(FancyBboxPatch((0.08, 0.30), 1.74, 3.20, boxstyle='round,pad=0,rounding_size=0.08', fc='#F2F6FB', ec=BLUE, lw=1.2))
ax.text(0.95, 3.38, 'Observed covariates', fontsize=6.6, color=BLUE, ha='center', va='center', fontweight='bold')
size = box(0.95, 2.82, 1.5, 0.42, 'Project size\n(LOC, capped)†', BLUE, lw=1.0)
cplx = box(0.95, 2.14, 1.5, 0.42, 'Cyclomatic\ncomplexity†', BLUE, lw=1.0)
age = box(0.95, 1.46, 1.5, 0.42, 'Project age', BLUE, lw=1.0)
lang = box(0.95, 0.78, 1.5, 0.42, 'Language\n(= analysis tool)', BLUE, lw=1.0)
td = box(3.30, 2.14, 1.45, 0.64, 'Technical debt\n(debt ratio,\nwithin language)', ORG, lw=1.8, fw='bold', col=NAVY)
out = box(5.15, 2.14, 1.30, 0.64, 'Sustained\nactivity\n(“success”)', ORG, lw=1.8, fw='bold', col=NAVY)
u = box(3.85, 3.62, 3.0, 0.36, 'Unmeasured: team, funding, governance, popularity', RED, ls=(0, (4, 2)))
sel = box(5.15, 0.78, 1.30, 0.66, 'Sample selection:\n≥ 9,000 stars\n(stars follow success)', GRY, ls=(0, (4, 2)))
# solid causal arrows
arrow((1.82, 1.70), (td['cx'] - td['w']/2, td['cy'] - 0.16), rad=0.10)
arrow((1.82, 1.05), (out['cx'] - 0.35, out['cy'] - out['h']/2), rad=0.30)
arrow(edge(td, 'r'), edge(out, 'l'), color=NAVY, lw=2.0)
# dashed: paths the design cannot exclude
arrow(edge(cplx, 'r'), (td['cx'] - td['w']/2, td['cy'] + 0.08), color=GRY, ls=(0, (3, 2)), both=True)
arrow((out['cx'] - 0.2, out['cy'] + out['h']/2), (td['cx'] + 0.35, td['cy'] + td['h']/2), color=RED, ls=(0, (3, 2)), rad=0.9)
arrow((u['cx'] - 0.95, u['cy'] - u['h']/2), (td['cx'] - 0.25, td['cy'] + td['h']/2), color=RED, ls=(0, (3, 2)))
arrow((u['cx'] + 1.05, u['cy'] - u['h']/2), (out['cx'] + 0.2, out['cy'] + out['h']/2), color=RED, ls=(0, (3, 2)))
arrow((out['cx'], out['cy'] - out['h']/2), (sel['cx'], sel['cy'] + sel['h']/2), color=GRY, ls=(0, (3, 2)))
ax.text(4.22, 3.22, 'reverse causation\n(same period)', fontsize=6.2, color=RED, ha='center', va='center', style='italic')
ax.text(2.17, 2.46, 'direction\nunknown', fontsize=6.2, color=GRY, ha='center', va='center', style='italic')
fig.savefig(FIG / 'fig8_dag.png', dpi=600, facecolor='white'); fig.savefig(FIG / 'fig8_dag.pdf', facecolor='white')
print('ok')
