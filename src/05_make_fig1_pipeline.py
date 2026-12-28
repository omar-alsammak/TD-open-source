"""Figure 1 (study pipeline), drawn at its FINAL printed width (5.6 in) so that every label is >= 6.5 pt in
the manuscript. The numbers in the boxes are typed in by hand (they come from results/*.json); update them if
the analysis changes. Output: figures/fig1_pipeline.png (600 dpi) and .pdf (vector).
"""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FIG = Path(__file__).resolve().parents[1] / "figures"; FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans']})
NAVY, BLUE, TEAL, ORG, GRY, TXT = '#1B2A49', '#1F5FA8', '#1E8C84', '#D9822B', '#6B7280', '#2F3745'
WID = 5.6; X0, BW = 0.35, 4.9          # box column
FT, FB = 8.2, 7.0                      # title / body font sizes (pt)
LT, LB = FT * 1.30 / 72, FB * 1.32 / 72  # line heights in inches
PAD, GAP = 0.09, 0.15

# ---- layout is computed top-down on a tall canvas, then the canvas is cropped to its content
H = 9.0
fig = plt.figure(figsize=(WID, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, WID); ax.set_ylim(0, H); ax.axis('off')
y = H - 0.05                            # cursor (top of next element)


def arrow(x, y1, y2):
    ax.annotate('', xy=(x, y2), xytext=(x, y1), arrowprops=dict(arrowstyle='-|>', color=NAVY, lw=1.0, shrinkA=0, shrinkB=0, mutation_scale=8))


def stage(num, title, lines, col):
    """White box with a coloured strip on the left; returns nothing, moves the cursor down."""
    global y
    h = PAD * 2 + LT + len(lines) * LB + 0.03
    ax.add_patch(FancyBboxPatch((X0, y - h), BW, h, boxstyle='round,pad=0,rounding_size=0.06', fc='white', ec=col, lw=1.2))
    ax.add_patch(FancyBboxPatch((X0, y - h), 0.07, h, boxstyle='round,pad=0,rounding_size=0.03', fc=col, ec=col, lw=0))
    ax.text(X0 + 0.2, y - PAD, f'{num}  {title}', fontsize=FT, fontweight='bold', color=NAVY, va='top')
    for i, l in enumerate(lines):
        ax.text(X0 + 0.2, y - PAD - LT - 0.03 - i * LB, l, fontsize=FB, color=TXT, va='top')
    y -= h


def down(g=GAP):
    global y
    arrow(WID / 2, y, y - g); y -= g


stage(1, 'Data collection', ['GitHub REST API: 300 candidate repositories (150 Java, 150 Python)'], BLUE); down()
stage(2, 'Outcome labelling', ['Four-indicator majority rule: 272 repositories (234 success, 38 failure)'], BLUE); down()
stage(3, 'Static analysis', ['PMD (Java); Pylint and Radon (Python); metrics per thousand lines of code'], TEAL); down()
stage(4, 'Within-language treatment', ['High vs low debt ratio relative to the same-language median;',
                                       'avoids the 90% Java-vs-Python split of a pooled median'], ORG); down()
stage(5, 'Data cleaning', ['6 repositories removed; final dataset: 266 repositories, 16 attributes'], TEAL); down()
stage(6, 'Adjustment set', ['Size (LOC), complexity, project age; language also in DML and forest.',
                            'Not bugs or smells per KLOC: they are components of the debt ratio.'], ORG)

# ---- fan-out to the three estimators
xs = [X0 + 0.8, WID / 2, X0 + BW - 0.8]
ytop = y; ybus = y - 0.17
for xc in xs: ax.plot([xc, xc], [ytop, ybus], color=NAVY, lw=1.0, solid_capstyle='butt')
ax.plot([xs[0], xs[-1]], [ybus, ybus], color=NAVY, lw=1.0, solid_capstyle='butt')
ax.text(WID / 2, ybus, 'Three estimators, one shared assumption: no unobserved confounding', fontsize=FB, color=GRY,
        style='italic', ha='center', va='center', bbox=dict(fc='white', ec='none', pad=2.0), zorder=5)
y_est = ybus - 0.17
for xc in xs: arrow(xc, ybus - 0.0, y_est)

EW, EG = 1.56, 0.11
est = [
    ('Propensity-score\nmatching', 'caliper 0.2 SD;\n112 of 132 matched\n', 'ATT = −0.125\n95% CI [−0.233, −0.049]\n\n'),
    ('Double machine\nlearning', 'Ridge, 5-fold\ncross-fitting; per 1 SD\nwithin language', 'Ratio θ = −0.056\n(p = 0.017)\nMinutes θ = −0.011\n(p = 0.51)'),
    ('Doubly robust\nforest learner', 'full sample;\nAIPW inference\n', 'ATE = −0.093\n95% CI [−0.175, −0.011]\n\n'),
]
eh = PAD * 2 + 2 * LT + 3 * LB + 0.07 + 4 * LB + 0.05
for k, (t, s, r) in enumerate(est):
    xl = X0 + k * (EW + EG)
    ax.add_patch(FancyBboxPatch((xl, y_est - eh), EW, eh, boxstyle='round,pad=0,rounding_size=0.06', fc='white', ec=BLUE, lw=1.2))
    ax.text(xl + EW / 2, y_est - PAD, t, fontsize=FT, fontweight='bold', color=NAVY, ha='center', va='top', linespacing=1.2)
    ax.text(xl + EW / 2, y_est - PAD - 2 * LT - 0.07, s, fontsize=FB, color=TXT, ha='center', va='top', linespacing=1.25)
    ax.text(xl + EW / 2, y_est - PAD - 2 * LT - 0.07 - 3 * LB - 0.05, r, fontsize=FB, color=BLUE, ha='center', va='top', fontweight='bold', linespacing=1.25)
ybot = y_est - eh
ybus2 = ybot - 0.17
for k in range(3): ax.plot([X0 + k * (EW + EG) + EW / 2] * 2, [ybot, ybus2], color=NAVY, lw=1.0, solid_capstyle='butt')
ax.plot([X0 + EW / 2, X0 + 2 * (EW + EG) + EW / 2], [ybus2, ybus2], color=NAVY, lw=1.0, solid_capstyle='butt')
y = ybus2; down(0.13)
stage(7, 'Robustness and sensitivity', ['Within-language placebo (10,000 permutations): p = 0.0025',
                                        'Cutoff sweep, seven cutoffs; AUC 0.776 vs 0.740 controls only',
                                        'Capping and learner sensitivity; overlap diagnostics; E-value'], ORG); down()

# ---- synthesis
sl = ['High debt is associated with about 9–13 points lower success rate,', 'conditional on observed covariates; size heterogeneity not established.']
sh = PAD * 2 + LT + len(sl) * LB + 0.03
ax.add_patch(FancyBboxPatch((X0, y - sh), BW, sh, boxstyle='round,pad=0,rounding_size=0.06', fc=NAVY, ec=NAVY))
ax.text(WID / 2, y - PAD, 'Synthesis', fontsize=FT + 0.5, fontweight='bold', color='white', ha='center', va='top')
for i, l in enumerate(sl): ax.text(WID / 2, y - PAD - LT - 0.03 - i * LB, l, fontsize=FB, color='white', ha='center', va='top')
ylow = y - sh

# ---- crop canvas to content
top, bot = H - 0.02, ylow - 0.03
fig.set_size_inches(WID, top - bot); ax.set_position([0, 0, 1, 1]); ax.set_ylim(bot, top)
fig.savefig(FIG / 'fig1_pipeline.png', dpi=600, facecolor='white'); fig.savefig(FIG / 'fig1_pipeline.pdf', facecolor='white')
print('fig1 size (in):', WID, round(top - bot, 2))
