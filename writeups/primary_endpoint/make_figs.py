"""Figures for the endpoint-label note. Every number is read from a file in figdata/:
  label_agreement.json  CTO labeling functions against TOP's label on completed TOP training and validation trials
  anatomy.json          the registry model's ranking errors by failure type on a TOP-like held-out split
  results.json          every comparison in the note (evaluate_endpoint.compare rows: ROC-AUC of both models, the
                        difference and its 95% paired bootstrap interval), and the fold-seed runs

    python writeups/primary_endpoint/make_figs.py    # needs matplotlib and numpy
"""
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use('pdf')
HERE = Path(__file__).resolve().parent
DATA, OUT = HERE / 'figdata', HERE / 'figs'
OUT.mkdir(exist_ok=True)

BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
NEUTRAL = '#a9a79f'
INK, INK2, MUTED = '#0b0b0b', '#52514e', '#898781'
GRID, AXIS = '#e1e0d9', '#c3c2b7'
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'], 'font.size': 8.5,
    'axes.edgecolor': AXIS, 'axes.linewidth': 0.8, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'axes.axisbelow': True,
    'grid.color': GRID, 'grid.linewidth': 0.6, 'grid.linestyle': '-', 'text.color': INK,
    'legend.frameon': False, 'pdf.fonttype': 42, 'figure.dpi': 200})
R = json.load(open(DATA / 'results.json'))


def row(key, model, baseline, phase='all'):
    """The comparison row of results.json for model vs baseline in one phase group."""
    for r in R[key]:
        if r['model'] == model and r['baseline'] == baseline and r['phase'] == phase:
            return r
    raise KeyError((key, model, baseline, phase))


def bars(ax, x, h, w, color, label=None, base=0.5):
    for xi, hi in zip(x, h):
        ax.add_patch(plt.Rectangle((xi - w / 2, base), w, hi - base, color=color, lw=0, label=label))
        label = None


def interval_rows(ax, rows, xlim):
    """Dot-and-interval rows: (label, est, lo, hi, emphasized)."""
    for i, (lab, est, lo, hi, emph) in enumerate(rows):
        y = len(rows) - 1 - i
        c = BLUE if emph else NEUTRAL
        ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle='round')
        ax.plot([est], [y], 'o', ms=6, color=c, mec='white', mew=1.5, zorder=3)
        ax.text(hi + (xlim[1] - xlim[0]) * 0.02, y, f'{est:+.3f}  [{lo:.3f}, {hi:.3f}]', va='center', fontsize=7.5,
                color=INK2)
    ax.axvline(0, color=AXIS, lw=0.9, zorder=0)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.grid(axis='y', visible=False)
    ax.tick_params(axis='y', length=0)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches='tight', pad_inches=0.03, metadata={'Creator': None, 'Producer': None})
    plt.close(fig)


# Fig 1: what TOP's label follows among completed trials
la = json.load(open(DATA / 'label_agreement.json'))
fig, ax = plt.subplots(figsize=(6.3, 2.5))
chans = [('pvalues', 'Primary-endpoint p-value vote', BLUE), ('linkage', 'Linked to a next-phase trial', ORANGE),
         ('results_reported', 'Results posted', AQUA)]
w = 0.24
for j, (k, name, c) in enumerate(chans):
    xs = np.arange(3) + (j - 1) * (w + 0.02)
    hs = [la[p][k]['auc'] for p in ['I', 'II', 'III']]
    bars(ax, xs, hs, w, c, label=name)
    for xi, hi in zip(xs, hs):
        ax.text(xi, max(hi, 0.5) + 0.008, f'{hi:.2f}', ha='center', va='bottom', fontsize=7, color=INK2)
ax.set_xticks(range(3))
ax.set_xticklabels([f"Phase {p}\n({la[p]['n_completed']:,} completed trials)" for p in ['I', 'II', 'III']])
ax.set_ylim(0.45, 0.92)
ax.set_xlim(-0.5, 2.5)
ax.set_ylabel("ROC-AUC against TOP's label")
ax.axhline(0.5, color=AXIS, lw=0.9)
ax.text(-0.47, 0.496, 'chance', ha='left', va='top', fontsize=7, color=MUTED)
ax.legend(loc='upper left', ncol=3, fontsize=7.5, bbox_to_anchor=(0, 1.12), handlelength=1.2, columnspacing=1.2)
ax.grid(axis='x', visible=False)
save(fig, 'fig1_label_agreement.pdf')

# Fig 2: where the remaining ranking errors are
an = json.load(open(DATA / 'anatomy.json'))['2010']
names = {'completed_fail': 'Completed, missed the endpoint', 'term_eff_safety': 'Stopped for efficacy or safety',
         'term_accrual': 'Stopped for slow accrual', 'term_other': 'Stopped, other or no reason',
         'withdrawn': 'Withdrawn before enrolling', 'term_business': 'Stopped for business reasons',
         'other_status': 'Other status'}
order = sorted(an, key=lambda k: an[k]['share'])
fig, ax = plt.subplots(figsize=(6.3, 2.4))
for i, k in enumerate(order):
    ax.barh(i, an[k]['share'] * 100, height=0.6, color=BLUE if k in ('completed_fail', 'term_eff_safety') else NEUTRAL,
            lw=0)
    ax.text(an[k]['share'] * 100 + 0.8, i, f"{an[k]['share'] * 100:.0f}%   (AUC {an[k]['auc_vs_success']:.2f}, "
            f"n = {an[k]['n']})", va='center', fontsize=7.5, color=INK2)
ax.set_yticks(range(len(order)))
ax.set_yticklabels([names[k] for k in order])
ax.tick_params(axis='y', length=0)
ax.set_xlim(0, 85)
ax.set_xlabel('Share of misordered (failure, success) pairs, %')
ax.grid(axis='y', visible=False)
save(fig, 'fig2_error_anatomy.pdf')

# Fig 3: the registry model trained on each label, fresh set
key, top, end = 'fresh_endpoint', 'top_label', 'endpoint_label'
groups = [('II', 'Phase II'), ('III', 'Phase III'), ('all', 'All')]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.7), gridspec_kw={'width_ratios': [1.3, 1.2]})
w = 0.36
for j, (attr, name, c) in enumerate([('auc_baseline', "Trained on TOP's label", NEUTRAL),
                                     ('auc_model', 'Trained on the endpoint label', BLUE)]):
    xs = np.arange(3) + (j - 0.5) * (w + 0.03)
    hs = [row(key, end, top, g)[attr] for g, _ in groups]
    bars(a1, xs, hs, w, c, label=name)
    for xi, hi in zip(xs, hs):
        a1.text(xi, hi + 0.005, f'{hi:.3f}', ha='center', va='bottom', fontsize=6.2, color=INK2)
a1.set_xticks(range(3))
a1.set_xticklabels([f"{n}\n(n = {row(key, end, top, g)['n']})" for g, n in groups])
a1.set_xlim(-0.6, 2.6)
a1.set_ylim(0.5, 0.78)
a1.set_ylabel(f"ROC-AUC, {row(key, end, top)['n']} fresh trials")
a1.grid(axis='x', visible=False)
a1.legend(loc='lower left', fontsize=7, bbox_to_anchor=(0, 1.0), ncol=2, handlelength=1.0, columnspacing=0.8)
rows = [(f"Fresh set, {n if g != 'all' else 'all'} ({row(key, end, top, g)['n']})", row(key, end, top, g)['delta'],
         row(key, end, top, g)['ci_low'], row(key, end, top, g)['ci_high'], True)
        for g, n in [('all', 'All'), ('II', 'Phase II'), ('III', 'Phase III')]]
d = row('dev_endpoint', end, top)
rows.append((f"Dev set, all ({d['n']:,})", d['delta'], d['ci_low'], d['ci_high'], False))
interval_rows(a2, rows, (-0.03, 0.21))
a2.set_xlabel('Endpoint label minus TOP label, ROC-AUC [95% CI]')
save(fig, 'fig3_registry_label.pdf')

# Fig 5: the same comparison under every check
checks = [('fresh_endpoint', 'endpoint_label', 'top_label', 'Main run'),
          ('fresh_endpoint', 'endpoint_label_same5801', 'top_label_same5801', 'Same 5,801 trials'),
          ('fresh_endpoint', 'endpoint_label_same1758', 'top_label_same1758', 'Same 1,758 TOP trials'),
          ('fresh_label_superiority', 'endpoint_label_superiority', 'top_label', 'Superiority analyses only'),
          ('fresh_label_first', 'endpoint_label_first', 'top_label', 'First analysis, not smallest p'),
          ('fresh_endpoint', 'endpoint_label_sanitize_all', 'top_label_sanitize_all', 'Criteria and titles filtered'),
          ('fresh_endpoint', 'endpoint_label_no_outcomes', 'top_label_no_outcomes', 'No outcome fields')]
rows = []
for k, m, b, name in checks:
    try:
        r = row(k, m, b)
    except KeyError:
        continue
    rows.append((f"{name} ({r['n']})", r['delta'], r['ci_low'], r['ci_high'], name == 'Main run'))
fig, ax = plt.subplots(figsize=(6.3, 0.42 * len(rows) + 0.7))
interval_rows(ax, rows, (-0.06, 0.16))
ax.set_xlabel('Endpoint label minus TOP label, ROC-AUC on fresh trials [95% CI]')
save(fig, 'fig5_checks.pdf')

# Fig 4: registry model, HINT and CTO's BioBERT baseline, each trained on each label, HINT-readable fresh trials
key = 'fresh_hint_subset'
arms = [('hint', 'HINT'), ('biobert', 'BioBERT + MLP'), ('registry', 'Registry model')]
fig, ax = plt.subplots(figsize=(5.6, 2.6))
w = 0.36
auc = R[key + '_auc']
arms = [(a, n) for a, n in arms if f'{a}_top' in auc and f'{a}_endpoint' in auc]
for j, (lab, name, c) in enumerate([('top', "Trained on TOP's label", NEUTRAL), ('endpoint', 'Trained on the endpoint label',
                                                                               BLUE)]):
    xs = np.arange(len(arms)) + (j - 0.5) * (w + 0.03)
    hs = [auc[f'{a}_{lab}'] for a, _ in arms]
    bars(ax, xs, hs, w, c, label=name)
    for xi, hi in zip(xs, hs):
        ax.text(xi, max(hi, 0.5) + 0.006, f'{hi:.3f}', ha='center', va='bottom', fontsize=7, color=INK2)
ax.set_xticks(range(len(arms)))
ax.set_xticklabels([n for _, n in arms])
ax.grid(axis='x', visible=False)
ax.set_xlim(-0.6, len(arms) - 0.4)
ax.set_ylim(0.45, 0.8)
ax.axhline(0.5, color=AXIS, lw=0.9, zorder=0)
ax.set_ylabel(f"ROC-AUC, {auc['n']} HINT-readable fresh trials")
ax.legend(loc='upper left', fontsize=7, handlelength=1.2)
save(fig, 'fig4_models.pdf')
print('figures ->', sorted(p.name for p in OUT.glob('*.pdf')))
