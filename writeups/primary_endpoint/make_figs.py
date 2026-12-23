"""Figures for the paper. Every number is read from a file in figdata/:
  label_agreement.json  CTO labeling functions against TOP's label on completed TOP training and validation trials
  anatomy.json          the registry model's ranking errors by failure type on a TOP-like held-out split
  results.json          every comparison in the paper (evaluate_endpoint.compare rows: ROC-AUC of both models, the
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


# The gain split into which trials the model learns from and which label they carry, within phases, with TOP-style
# labels that do not read CTO's p-value vote
ALL, SAME, END = 'top_label_no_pvotes', 'top_label_no_pvotes_same5801', 'endpoint_label_same5801'
steps = [('top_label', ALL, 'P-values in the labels,\nall rows'),
         (SAME, ALL, 'Only the 5,801 trials,\nno p-values'),
         (END, ALL, 'Both: endpoint label\non the 5,801 trials'),
         (END, SAME, 'On the 5,801 trials: endpoint\nlabel on all of them'),
         ('endpoint_on_pool_same5801', SAME, 'only on the 4,043\ntrials outside TOP'),
         ('endpoint_on_top_same5801', SAME, "only on\nTOP's 1,758 trials")]
fig, ax = plt.subplots(figsize=(6.3, 3.8))
for i, (m, b, name) in enumerate(steps):
    for off, k, c, lab in [(0.17, 'fresh_endpoint', BLUE, 'Fresh set (922)'), (-0.17, 'dev_endpoint', NEUTRAL,
                                                                            'Development set (3,271)')]:
        r, y = row(k, m, b, 'within'), len(steps) - 1 - i + off
        ax.plot([r['ci_low'], r['ci_high']], [y, y], color=c, lw=2, solid_capstyle='round')
        ax.plot([r['delta']], [y], 'o', ms=6, color=c, mec='white', mew=1.5, zorder=3, label=lab if i == 0 else None)
        ax.text(r['ci_high'] + 0.003, y, f"{r['delta']:+.3f}  [{r['ci_low']:.3f}, {r['ci_high']:.3f}]", va='center',
                fontsize=7.5, color=INK2)
ax.axvline(0, color=AXIS, lw=0.9, zorder=0)
ax.axhline(2.5, color=AXIS, lw=0.8, ls=(0, (4, 3)), zorder=0)  # the starting point changes here
ax.set_yticks(range(len(steps)))
ax.set_yticklabels([s[2] for s in steps][::-1])
ax.set_xlim(-0.03, 0.125)
ax.set_ylim(-0.5, len(steps) - 0.5)
ax.grid(axis='y', visible=False)
ax.tick_params(axis='y', length=0)
ax.set_xlabel('Difference in within-phase ROC-AUC [95% CI]')
ax.legend(loc='lower left', fontsize=7.5, bbox_to_anchor=(0, 1.0), ncol=2, handlelength=1.0)
save(fig, 'split.pdf')

# What TOP's label follows among completed trials
la = json.load(open(DATA / 'label_agreement.json'))
fig, ax = plt.subplots(figsize=(6.3, 2.5))
chans = [('pvalues', 'Primary p-value', BLUE), ('linkage', 'Linked to a next-phase trial', ORANGE),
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
save(fig, 'label_agreement.pdf')

# Where the remaining ranking errors are
an = json.load(open(DATA / 'anatomy.json'))['2010']
names = {'completed_fail': 'Completed, labeled a failure', 'term_eff_safety': 'Stopped for efficacy or safety',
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
save(fig, 'error_anatomy.pdf')

# The main comparison under every check
checks = [('fresh_endpoint', 'endpoint_label', 'top_label', 'Main result'),
          ('fresh_label_superiority', 'endpoint_label_superiority', 'top_label', 'Superiority analyses only'),
          ('fresh_label_first', 'endpoint_label_first', 'top_label', 'First analysis, not smallest p-value'),
          ('fresh_below_025', 'endpoint_label', 'top_label', 'p-value below 0.025'),
          ('fresh_divided_alpha', 'endpoint_label', 'top_label', '0.05 divided by the number of analyses'),
          ('fresh_label_all_primary', 'endpoint_label', 'top_label', 'Every tested primary outcome must pass'),
          ('fresh_one_analysis', 'endpoint_label', 'top_label', 'Trials with a single analysis'),
          ('fresh_completed_only', 'endpoint_label', 'top_label', 'Completed trials'),
          ('fresh_endpoint', 'endpoint_label_sanitize_all', 'top_label_sanitize_all', 'Criteria and titles filtered too'),
          ('fresh_endpoint', 'endpoint_label_no_outcomes', 'top_label_no_outcomes', 'No outcome fields')]
fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.6), sharey=True)
for ax, group, title in zip(axes, ['all', 'within'], ['All pairs', 'Within phases']):
    rows = [(f"{name} ({r['n']})", r['delta'], r['ci_low'], r['ci_high'], name == 'Main result')
            for name, r in [(name, row(k, m, b, group)) for k, m, b, name in checks]]
    interval_rows(ax, rows, (-0.012, 0.2))
    ax.set_title(title, fontsize=8.5, color=INK2, loc='left')
    ax.set_xticks([0, 0.05, 0.1])
    ax.set_xlabel('Difference in ROC-AUC [95% CI]')
save(fig, 'checks.pdf')
print('figures ->', sorted(p.name for p in OUT.glob('*.pdf')))
