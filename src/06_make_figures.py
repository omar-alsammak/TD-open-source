"""Draw Figures 2-7 of the paper at their FINAL printed size (5.83 in wide) so that all text is >= 6.5 pt
when the figure is placed in the manuscript. Reads results/results_primary.json, results/figure_data.npz
(written by 01_primary_analysis.py) and results/results_learner_sensitivity.json (written by 04_...).

Outputs: figures/fig2_expl, fig3_psm, fig4_dml, fig5_forest, fig6_compare, fig7_robust as 600-dpi PNG and vector PDF.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import FuncFormatter
import td_common as m

W = 5.83                      # printed width in inches (= text width of the manuscript)
m.FIGURES.mkdir(exist_ok=True)
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
    'font.size': 7.5, 'axes.titlesize': 8, 'axes.labelsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 6.8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.7,
    'axes.grid': True, 'grid.alpha': .25, 'grid.linewidth': .5, 'xtick.major.width': .7, 'ytick.major.width': .7,
    'xtick.major.size': 3, 'ytick.major.size': 3, 'axes.axisbelow': True, 'savefig.facecolor': 'white'})
BLUE, ORANGE, GRAY, RED, PURPLE = '#1F5FA8', '#D9822B', '#8A8F98', '#B23A48', '#7E57C2'
R = json.load(open(m.RESULTS / 'results_primary.json'))
Z = np.load(m.RESULTS / 'figure_data.npz')
LS = json.load(open(m.RESULTS / 'results_learner_sensitivity.json'))
df = m.load_and_prepare(m.DATA)
num = lambda x, nd=3: f'{x:.{nd}f}'.replace('-', '−')
sgn = lambda x, nd=1: f'{x:+.{nd}f}'.replace('-', '−')

def save(fig, name):
    fig.savefig(m.FIGURES / f'{name}.png', dpi=600, bbox_inches='tight', pad_inches=0.04)
    fig.savefig(m.FIGURES / f'{name}.pdf', bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)

def title(ax, s): ax.set_title(s, loc='left', fontweight='bold', pad=4)

# ------------------------------------------------------------------ Figure 2
fig, axes = plt.subplots(2, 3, figsize=(W, 4.1)); fig.subplots_adjust(hspace=.62, wspace=.42)
vars_ = [('technical_debt_minutes', 'Technical-debt minutes (thousands)', 1e3), ('debt_ratio', 'Debt ratio', 1),
         ('bugs_per_kloc', 'Bugs per KLOC', 1), ('smells_per_kloc', 'Smells per KLOC', 1),
         ('complexity_avg', 'Average cyclomatic complexity', 1)]
for ax, (v, lab, sc) in zip(axes.flat, vars_):
    lo, hi = df[v].min() / sc, np.percentile(df[v] / sc, 99.5); bins = np.linspace(lo, hi, 19)
    for g, col, nm in [('success', BLUE, 'Success'), ('failure', RED, 'Failure')]:
        ax.hist(df.loc[df.label == g, v] / sc, bins=bins, density=True, alpha=.55, color=col, label=nm, lw=0)
    ax.set_xlabel(lab); ax.set_ylabel('Density'); ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{y:g}'))
axes[0, 0].legend(frameon=False, loc='upper right')
ax = axes[1, 2]; ax.axis('off'); ax.grid(False)
med = df.groupby('label')[[v for v, _, _ in vars_]].median()
fm = lambda v, x: f'{x:,.0f}' if x >= 1000 else (f'{x:.3f}' if v == 'debt_ratio' else f'{x:.1f}')
names = ['TD minutes', 'Debt ratio', 'Bugs/KLOC', 'Smells/KLOC', 'Complexity']
cell = [[nm_, fm(v, med.loc['failure', v]), fm(v, med.loc['success', v])] for nm_, (v, _, _) in zip(names, vars_)]
tb = ax.table(cellText=cell, colLabels=['Median', 'Failure', 'Success'], colWidths=[.46, .27, .27], bbox=[0, .05, 1, .7], cellLoc='center')
tb.auto_set_font_size(False); tb.set_fontsize(5.6)
for (r, c), cl in tb.get_celld().items():
    cl.set_linewidth(.4); cl.set_edgecolor('#999')
    if c == 0: cl.set_text_props(ha='left'); cl._loc = 'left'
    if r == 0: cl.set_text_props(fontweight='bold')
ax.set_title(f'(f) Medians by outcome\n(failure n = {int((df.label=="failure").sum())}, success n = {int((df.label=="success").sum())})', fontsize=7, pad=2, loc='left', fontweight='bold')
for i, ax in enumerate(axes.flat[:5]): ax.text(-0.02, 1.07, f'({"abcde"[i]})', transform=ax.transAxes, fontweight='bold', fontsize=8, ha='right')
save(fig, 'fig2_expl')

# ------------------------------------------------------------------ Figure 3
P = R['psm']; cols = P['cols']; nm = {'loc': 'Lines of code', 'complexity_avg': 'Avg. complexity', 'project_age': 'Project age'}
fig = plt.figure(figsize=(W, 4.7)); gs = GridSpec(2, 2, figure=fig, hspace=.55, wspace=.34, height_ratios=[1, 1.05])
a = fig.add_subplot(gs[0, 0]); yp = np.arange(len(cols))[::-1]
for y_, c in zip(yp, cols):
    a.plot([P['smd_before'][c], P['smd_after'][c]], [y_, y_], color=GRAY, lw=.8, zorder=1)
a.scatter([P['smd_before'][c] for c in cols], yp, color=RED, s=22, label='Before matching', zorder=3)
a.scatter([P['smd_after'][c] for c in cols], yp, color=BLUE, s=22, label='After matching', zorder=3)
a.axvline(0, color='k', lw=.8)
for x in (-.1, .1): a.axvline(x, color=GRAY, ls=':', lw=.8)
a.set_yticks(yp); a.set_yticklabels([nm[c] for c in cols]); a.set_xlabel('Standardized mean difference'); a.set_xlim(-.14, .22); a.set_ylim(-.6, 3.5)
a.legend(frameon=False, loc='upper right', borderaxespad=0); title(a, '(a) Covariate balance')
b = fig.add_subplot(gs[0, 1]); bins = np.linspace(0.2, 0.9, 29); e, Tt = Z['e'], Z['Tt']
b.hist(e[Tt == 0], bins=bins, color=BLUE, alpha=.6, lw=0, label='Low debt (control)'); b.hist(e[Tt == 1], bins=bins, color=ORANGE, alpha=.6, lw=0, label='High debt (treated)')
b.set_ylim(0, 42); b.set_xlabel('Estimated propensity score'); b.set_ylabel('Projects'); b.legend(frameon=False, loc='upper right'); title(b, '(b) Propensity-score overlap')
c = fig.add_subplot(gs[1, :]); boots = Z['boots']; att = P['att']; lo, hi = P['ci']
c.hist(boots, bins=60, color=PURPLE, alpha=.7, lw=.3, edgecolor='white')
c.set_ylim(0, 330); c.axvline(att, color='k', lw=1.2, ymax=.78, label=f'ATT = {num(att)}'); c.axvline(lo, color=RED, ls='--', lw=1, ymax=.78, label=f'95% CI [{num(lo)}, {num(hi)}]'); c.axvline(hi, color=RED, ls='--', lw=1, ymax=.78)
c.axvline(0, color=GRAY, ls=':', lw=.9, ymax=.78); c.set_xlabel('ATT (change in probability of success)'); c.set_ylabel('Bootstrap resamples'); c.legend(frameon=False, loc='upper center', ncol=2)
title(c, f'(c) Bootstrap distribution ({len(boots):,} resamples)')
save(fig, 'fig3_psm')

# ------------------------------------------------------------------ Figure 4
D = R['dml']; d1, d2 = D['debt_ratio_z'], D['td_minutes_z']
fig = plt.figure(figsize=(W, 4.7)); gs = GridSpec(2, 2, figure=fig, hspace=.6, wspace=.36, height_ratios=[1.35, .7])
a = fig.add_subplot(gs[0, 0]); Dr, Yr, Y = Z['Dr'], Z['Yr'], Z['Y']
a.scatter(Dr[Y == 1], Yr[Y == 1], s=7, color=BLUE, alpha=.55, lw=0, label='Success'); a.scatter(Dr[Y == 0], Yr[Y == 0], s=7, color=RED, alpha=.6, lw=0, label='Failure')
xl = np.linspace(Dr.min(), Dr.max(), 20); a.plot(xl, d1['theta'] * xl, color='k', lw=1.4, label=f"θ = {num(d1['theta'])}")
a.set_xlabel('Residualized debt ratio (within-language z-score)'); a.set_ylabel('Residualized outcome'); a.set_ylim(-1.45, 0.55); a.legend(frameon=False, loc='lower center', ncol=3, columnspacing=.5, handletextpad=.2, handlelength=1.4); title(a, '(a) Residual on residual')
b = fig.add_subplot(gs[0, 1]); labs = ['Debt ratio\n(per 1 SD)', 'Debt minutes\n(per 1 SD)']
for i, d in enumerate([d1, d2]):
    b.errorbar(d['theta'], 1 - i, xerr=[[d['theta'] - d['ci'][0]], [d['ci'][1] - d['theta']]], fmt='o', color=BLUE, capsize=3, lw=1.4, ms=4.5)
    b.text(.052, 1 - i, f"θ = {num(d['theta'])}\np = {d['p']:.3f}", va='center', fontsize=7)
b.axvline(0, color='k', ls='--', lw=.8); b.set_yticks([1, 0]); b.set_yticklabels(labs); b.set_ylim(-.6, 1.6); b.set_xlim(-.12, .14)
b.set_xlabel('Effect on probability of success (95% CI)'); title(b, '(b) Primary adjustment set')
c = fig.add_subplot(gs[1, :]); vals = [d1['resid_share'] * 100, float(Z['resid_share_full']) * 100]
c.barh([1, 0], vals, color=[BLUE, RED], height=.5)
for y_, v in zip([1, 0], vals): c.text(v + 1.2, y_, f'{v:.1f}%', va='center', fontweight='bold', fontsize=7.5)
c.set_yticks([1, 0]); c.set_yticklabels(['Size, complexity,\nlanguage, age', '+ bugs and smells\nper KLOC']); c.set_xlim(0, 112); c.grid(axis='y', visible=False)
c.set_xlabel('Treatment (debt-ratio) variance left after adjustment (%)'); title(c, '(c) Overlap diagnostic')
save(fig, 'fig4_dml')

# ------------------------------------------------------------------ Figure 5
C = R['cf']; sub = C['subgroups']; imp = C['importances']; ate = C['ate']
fig = plt.figure(figsize=(W, 6.3)); gs = GridSpec(3, 2, figure=fig, hspace=.62, wspace=.5, height_ratios=[1.05, 1, 1.05])
a = fig.add_subplot(gs[0, :])
items = [('All projects', ate, C['ci'], len(df))] + [(k, sub[k]['ate'], sub[k]['ci'], sub[k]['n'])
         for k in ['LOC lowest third', 'LOC middle third', 'LOC highest third', 'Java', 'Python']]
for i, (k, v, ci, n) in enumerate(items):
    y_ = len(items) - 1 - i; col = BLUE if i == 0 else GRAY
    a.errorbar(v, y_, xerr=[[v - ci[0]], [ci[1] - v]], fmt='o', color=col, capsize=2.5, lw=1.3, ms=4)
    a.text(.2, y_, f'{num(v)}  [{num(ci[0])}, {num(ci[1])}]', va='center', fontsize=7)
a.axvline(0, color='k', ls='--', lw=.8); a.set_yticks(range(len(items))); a.set_yticklabels([f'{k} (n = {n})' for k, _, _, n in items[::-1]])
a.set_xlim(-.4, .5); a.set_xticks([-.4, -.3, -.2, -.1, 0, .1]); a.set_xlabel('Effect on probability of success (95% CI)', loc='left')
a.text(.2, len(items) - .35, 'Estimate [95% CI]', fontsize=7, fontweight='bold', va='bottom'); a.set_ylim(-.6, len(items) - .1)
title(a, '(a) Average and subgroup effects (AIPW)')
b = fig.add_subplot(gs[1, 0]); nmz = {'loc': 'Lines of code', 'complexity_avg': 'Avg. complexity', 'project_age': 'Project age', 'lang_java': 'Java (language)'}
s_ = pd.Series(imp).sort_values(); b.barh([nmz[k] for k in s_.index], s_.values, color=BLUE, alpha=.85, height=.55)
for y_, v in enumerate(s_.values): b.text(v + .012, y_, f'{v:.2f}' if v >= .01 else f'{v:.3f}', va='center', fontsize=7)
b.set_xlim(0, .56); b.grid(axis='y', visible=False); b.set_xlabel('Importance (second-stage forest)'); title(b, '(b) Variable importance (descriptive)')
d = fig.add_subplot(gs[1, 1]); raw, T = Z['raw'], Z['T']; bins = np.linspace(0, 1, 26)
d.hist(raw[T == 0], bins=bins, color=BLUE, alpha=.6, lw=0, label='Low debt'); d.hist(raw[T == 1], bins=bins, color=ORANGE, alpha=.6, lw=0, label='High debt')
for x in (.05, .95): d.axvline(x, color='k', ls=':', lw=.9)
d.set_xlabel('Cross-fitted propensity score'); d.set_ylabel('Projects'); d.legend(frameon=False, loc='upper left'); title(d, '(c) Overlap (clipping bounds dotted)')
c = fig.add_subplot(gs[2, :]); loc, hat = Z['loc'], Z['hat']
c.scatter(loc, hat, s=7, color=BLUE, alpha=.5, lw=0); c.axhline(0, color=GRAY, ls='--', lw=.8); c.axhline(ate, color=RED, lw=1.1, label=f'ATE = {num(ate)}')
c.set_xscale('log'); c.set_xlabel('Lines of code (log scale)'); c.set_ylabel('Fitted effect (in sample)'); c.legend(frameon=False, loc='lower right'); title(c, '(d) Fitted effect by project size (in-sample, second stage)')
save(fig, 'fig5_forest')

# ------------------------------------------------------------------ Figure 6
pl = R['placebo']; ps = R['psm']; d1 = R['dml']['debt_ratio_z']
others = [v['ate'] * 100 for k, v in LS['aipw'].items() if 'propensity=Logistic' not in k or 'outcome=GB' not in k]
rows = [('Raw gap, pooled\n(language-confounded)', -14.3, [-22.5, -6.4], GRAY, 's', '−14.3 pp  [−22.5, −6.4]'),
        ('Raw gap, within language', -pl['real_gap'] * 100, [-pl['gap_ci'][1] * 100, -pl['gap_ci'][0] * 100], GRAY, 's', None),
        ('PSM ATT\n(112 of 132 matched)', ps['att'] * 100, [x * 100 for x in ps['ci']], BLUE, 'o', None),
        ('Forest learner ATE\n(full sample)', ate * 100, [x * 100 for x in C['ci']], BLUE, 'o', None),
        ('Forest learner, five other\nnuisance-model combinations', None, None, '#6F9BD1', 'o', None),
        ('DoubleML, debt ratio\n(per 1 SD; different estimand)', d1['theta'] * 100, [x * 100 for x in d1['ci']], ORANGE, 'D', None)]
fig, ax = plt.subplots(figsize=(W, 3.5)); n = len(rows)
for i, (lab, v, ci, col, mk, txt) in enumerate(rows):
    y_ = n - 1 - i
    if v is None:
        ax.scatter(others, [y_] * len(others), s=22, color=col, zorder=3, lw=0); ax.plot([min(others), max(others)], [y_, y_], color=col, lw=1.2, zorder=2)
        ax.text(2, y_, f'{sgn(max(others))} to {sgn(min(others))} pp (point estimates)', va='center', fontsize=6.8); continue
    ax.errorbar(v, y_, xerr=[[v - ci[0]], [ci[1] - v]], fmt=mk, color=col, capsize=3, lw=1.4, ms=5, mfc=('white' if mk == 'D' else col))
    ax.text(2, y_, f'{sgn(v)} pp  [{sgn(ci[0])}, {sgn(ci[1])}]'.replace('+', ''), va='center', fontsize=6.8)
ax.axvline(0, color='k', lw=.9); ax.set_yticks(range(n)); ax.set_yticklabels([r[0] for r in rows[::-1]]); ax.set_xlim(-26, 24); ax.set_ylim(-.6, n - .4)
ax.set_xlabel('Effect of high technical debt on probability of success, percentage points (95% CI)')
save(fig, 'fig6_compare')

# ------------------------------------------------------------------ Figure 7
fx, real = Z['fx'], pl['real_gap']; sw = R['threshold_within_language']; AU = R['auc']
fig = plt.figure(figsize=(W, 4.7)); gs = GridSpec(2, 2, figure=fig, hspace=.6, wspace=.36, height_ratios=[1, .95])
a = fig.add_subplot(gs[0, 0]); a.hist(-fx * 100, bins=np.arange(-18, 18.1, 2), color='#607D8B', alpha=.8, lw=.4, edgecolor='white')
a.axvline(-real * 100, color=RED, lw=1.6, ymax=.84, label=f'Observed = {sgn(-real*100)} pp'); a.axvline(0, color=GRAY, ls='--', lw=.8, ymax=.84)
a.set_xlabel('Gap in success rate, high minus low debt (pp)'); a.set_ylabel('Permutations'); a.set_ylim(0, 3200); a.legend(frameon=False, loc='upper right')
a.text(.97, .52, f'{pl["B"]:,}\npermutations\np = {pl["p"]:.4f}', transform=a.transAxes, ha='right', va='top', fontsize=7)
title(a, '(a) Within-language placebo')
b = fig.add_subplot(gs[0, 1]); pc = [s['pct'] for s in sw]; ef = np.array([s['effect'] * 100 for s in sw]); el = np.array([s['ci'][0] * 100 for s in sw]); eh = np.array([s['ci'][1] * 100 for s in sw])
b.errorbar(pc, ef, yerr=[ef - el, eh - ef], fmt='o-', color=ORANGE, capsize=2.5, lw=1.3, ms=4); b.axhline(0, color=GRAY, ls='--', lw=.8)
b.set_xlabel('Within-language percentile cutoff for "high debt"'); b.set_ylabel('Success-rate gap, high − low (pp)'); b.set_xticks(pc); title(b, '(b) Cutoff sweep (95% bootstrap CI)')
c = fig.add_subplot(gs[1, :]); keys = [('TD only', 'Debt metrics only', ORANGE), ('Controls only', 'Controls only\n(size, complexity, language)', GRAY), ('Full model', 'Debt metrics + controls', BLUE)]
for i, (k, lab, col) in enumerate(keys):
    v, ci = AU[k]['auc'], AU[k]['ci']
    c.errorbar(v, 2 - i, xerr=[[v - ci[0]], [ci[1] - v]], fmt='o', color=col, capsize=3, lw=1.5, ms=6)
    c.text(ci[1] + .012, 2 - i, f'{v:.3f}  [{ci[0]:.2f}, {ci[1]:.2f}]', va='center', fontsize=7)
c.axvline(.5, color=RED, ls='--', lw=1, label='Chance (0.5)'); c.set_yticks([2, 1, 0]); c.set_yticklabels([k[1] for k in keys]); c.set_ylim(-.6, 2.6); c.set_xlim(.45, 1.0)
c.set_xlabel('Cross-validated AUC (95% bootstrap CI)'); c.legend(frameon=False, loc='lower right'); c.grid(axis='y', visible=False); title(c, '(c) Predictive validity')
save(fig, 'fig7_robust')
print('figures written to', m.FIGURES)
