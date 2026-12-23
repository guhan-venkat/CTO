"""Figures for the paper. Every number is read from a file in figdata/:
  label_agreement.json  CTO labeling functions against TOP's label on completed TOP training and validation trials
  anatomy.json          the registry model's ranking errors by failure type on a TOP-like held-out split
  results.json          every comparison in the paper (evaluate_endpoint.compare rows: ROC-AUC of both models, the
                        difference and its 95% paired bootstrap interval)

    python writeups/primary_endpoint/make_figs.py    # needs matplotlib, numpy and pandas
"""
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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


def auc(key, model, phase='all'):
    """The ROC-AUC of one model in a set, from whichever comparison row holds it."""
    for r in R[key]:
        for side in ('model', 'baseline'):
            if r[side] == model and r['phase'] == phase:
                return r[f'auc_{side}']
    raise KeyError((key, model, phase))


def minus(text):
    """A typographic minus sign, as on the axes."""
    return text.replace('-', '\N{MINUS SIGN}')


def panel(ax, letter, x):
    ax.text(x, 1.04, letter, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom')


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
        ax.text(hi + (xlim[1] - xlim[0]) * 0.02, y, minus(f'{est:+.3f}  [{lo:.3f}, {hi:.3f}]'), va='center', fontsize=7.5,
                color=INK2)
    ax.axvline(0, color=AXIS, lw=0.9, zorder=0)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.grid(axis='y', visible=False)
    ax.tick_params(axis='y', length=0)


def save(fig, name, tight=True):
    if tight:
        fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches='tight', pad_inches=0.03, metadata={'Creator': None, 'Producer': None})
    plt.close(fig)


# Figure 1: agreement of the benchmarks' labels with the posted results
lab = json.load(open(DATA / 'benchmark_labels.json'))
hum = pd.read_csv(HERE.parents[1] / 'primary_endpoint' / 'trials' / 'human_labeled.csv').drop_duplicates('nct_id')
hum = hum[(hum.completed == 1) & hum.label.notna()]  # CTO's human labels on completed trials that have a posted result
USES_P = {"CTO's probability, cut at 0.75", "Extended TOP's label"}
groups_b = [('1,758 trials in TOP', lab['significant_in_top'], [
                ("TOP's label", lab['top_in_top']), ("CTO's 0/1 label", lab['cto_in_top']),
                ("CTO's probability, cut at 0.75", lab['cto_075_in_top'])]),
            ('4,043 trials outside TOP', lab['significant_outside'], [
                ("CTO's 0/1 label", lab['cto_outside']), ("CTO's probability, cut at 0.75", lab['cto_075_outside']),
                ("Extended TOP's label, no p-values", lab['estimate_outside']),
                ("Extended TOP's label", lab['estimate_with_pvalues_outside'])]),
            (f'{len(hum):,} completed trials in\nthe human-labeled set', hum.label.mean(), [
                ("CTO's human label", (hum.label == hum.human_label).mean())])]
fig, ax = plt.subplots(figsize=(5.4, 3.3))
y, ticks = 11.0, []
for title, success, items in groups_b:
    y -= 0.5 * title.count('\n')  # room for a heading of two lines
    ax.text(-0.02, y + 0.3 * title.count('\n'), title, transform=ax.get_yaxis_transform(), fontsize=8, color=INK, va='center', ha='right', fontweight='bold')
    ax.plot([100 * success] * 2, [y - 0.55, y - len(items) - 0.45], color=INK, lw=1.3, ls=(0, (3, 2)), zorder=3,
            label='Calling every trial a success' if not ticks else None)
    for name, v in items:
        y -= 1
        # these labels draw on the posted p-value, so they agree with it partly by construction
        ax.barh(y, 100 * v, height=0.6, color=NEUTRAL if name in USES_P else BLUE, lw=0, zorder=2)
        ax.text(100 * v + 1.2, y, f'{100 * v:.0f}%', va='center', fontsize=7.5, color=INK2)
        ticks.append((y, name))
    y -= 1.5
ax.set_yticks([t[0] for t in ticks])
ax.set_yticklabels([t[1] for t in ticks])
ax.tick_params(axis='y', length=0)
ax.set_xlim(0, 104)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_ylim(-1.6, 11.6)
ax.set_xlabel('Agreement with the posted result, %')
ax.grid(axis='y', visible=False)
handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE, lw=0), plt.Rectangle((0, 0), 1, 1, color=NEUTRAL, lw=0), ax.lines[0]]
ax.legend(handles, ['Does not use the p-value to separate results', 'Uses it to separate results', 'Calling every trial a success'], loc='upper center',
          bbox_to_anchor=(0.2, -0.17), ncol=3, fontsize=7.5, handlelength=1.4, columnspacing=1.2)
save(fig, 'labels.pdf')

# Figure 2: the main result, training on posted results minus training on each benchmark
CTO_MAIN = 'cto_prob'  # the version of CTO's label that does best on the development set
views = [('fresh', 'Test, current records (922)'), ('fresh_oct2024', 'Test, archived records (910)'),
         ('fresh_oct2024_running', 'Under way, archived (306)'), ('dev', 'Development (3,271)')]
HUMAN = 'human_completed_no_endpoint_label'
VIEWS = [*views, (HUMAN, 'Human-labeled, completed (1,197)'), (None, 'Verdicts (203)')]
both = {(r['set'], r['pairs'], r['model'], r['baseline']): r for r in R['refits']['both_sources']}
check = {(r['phase'], r['model'], r['baseline']): r for r in R['label_check']['models']
         if (r['sample'], r['target']) == ('all', 'published')}
old = {'extended_top': 'top_label', 'top': 'top_label_no_pool'}
fig, axes = plt.subplots(1, 2, figsize=(6.9, 5.7), sharey=True)
for ax, pairs, title in zip(axes, ['all', 'within'], ['a    All pairs', 'b    Within phase']):
    y, ticks = 0, []
    for arm, name in [('top', 'TOP (8,436 trials)'), (CTO_MAIN, 'CTO (59,870 trials)'),
                      ('extended_top', 'Extended TOP (60,066 trials)')]:
        if pairs == 'all':
            ax.text(-0.85, y, name, transform=ax.get_yaxis_transform(), fontsize=8, color=INK, va='center', fontweight='bold')
        for key, view in VIEWS:  # the verdicts have no refits, so their interval is for the scored trials only
            y -= 1
            end = '_oct2024' if key and 'oct2024' in key else ''
            names = [(f'trees_endpoint{end}', f'trees_{arm}{end}'), ('endpoint_label', old.get(arm))]
            r = (next(both[key, pairs, *n] for n in names if (key, pairs, *n) in both) if key else
                 check[pairs, 'endpoint_label', old.get(arm, f'trees_{arm}')])
            ax.plot([r['ci_low'], r['ci_high']], [y, y], color=BLUE, lw=2, solid_capstyle='round')
            planned = (arm, key, pairs) == ('extended_top', 'fresh', 'all')  # the main comparison of the protocol
            ax.plot([r['delta']], [y], 'o' if key else 's', ms=6.5 if key else 6, color='white' if planned else BLUE,
                    mec=BLUE if planned else 'white', mew=1.5 if planned else 1.2, zorder=3)
            ax.text(0.197, y, minus(f"{r['delta']:+.3f}  [{r['ci_low']:.3f}, {r['ci_high']:.3f}]"), va='center', fontsize=7.5,
                    color=INK2)
            ticks.append((y, view))
        y -= 1.5
    ax.axvline(0, color=INK2, lw=0.9, zorder=1)
    ax.set_yticks([t[0] for t in ticks])
    ax.set_yticklabels([t[1] for t in ticks])
    ax.tick_params(axis='y', length=0)
    ax.set_xlim(-0.055, 0.4)
    ax.set_xticks([0, 0.1])
    ax.set_ylim(y + 0.9, 0.6)
    ax.set_title(title, fontsize=9, color=INK, loc='left', fontweight='bold')
    ax.set_xlabel('Gain in ROC-AUC from training on posted\nresults [95% CI]', x=0.36)
    ax.grid(axis='y', visible=False)
save(fig, 'main.pdf')

# Supplementary: how many posted results it takes
fig, ax = plt.subplots(figsize=(4.9, 3.0))
sizes = [1000, 2000, 4000, 5801]
for key, c, name in [('fresh', BLUE, 'Test trials'), ('dev', AQUA, 'Development trials')]:
    ys = [R['refits']['mean_auc'][f'{key} size{n}']['all'] for n in sizes[:-1]] + [auc(f'{key}_endpoint', 'endpoint_label')]
    ax.plot(sizes, ys, color=c, lw=1.8, marker='o', ms=5.5, mec='white', mew=1.1, zorder=3, label=name)
    ax.axhline(auc(f'{key}_endpoint', 'top_label'), color=c, lw=1.1, ls=(0, (4, 3)), zorder=2)
ax.text(20500, auc('fresh_endpoint', 'top_label') + 0.002, 'Extended TOP\n(60,066 trials)', fontsize=7.5, color=INK2,
        va='bottom', ha='right')
# the development trials added: these start in 2014 or later, and only the test trials can score the result
for model, mark, text in [('trees_endpoint_later', 'o', 'Posted results'),
                          ('trees_extended_top_later_same', '^', "Extended TOP's labels")]:
    v = auc('learners_fresh', model)
    ax.plot([9072], [v], mark, ms=6.5, mfc='white', mec=BLUE, mew=1.5, zorder=4)
    ax.text(9800, v, text, fontsize=7.5, color=INK2, va='center')
ax.text(9800, 0.741, '3,271 later\ntrials added\n(test only)', fontsize=7.5, color=MUTED, va='center',
        bbox={'fc': 'white', 'ec': 'none', 'pad': 0.5})
ax.legend(loc='lower right', bbox_to_anchor=(0.74, 0.02), fontsize=7.5, handlelength=1.6)
ax.set_xscale('log')
ax.set_xlim(900, 21000)
ax.set_ylim(0.635, 0.768)
ax.set_xticks([*sizes, 9072])
ax.set_xticklabels(['1,000', '2,000', '4,000', '5,801', '9,072'])
ax.tick_params(axis='x', labelsize=7.5)
ax.minorticks_off()
ax.set_xlabel('Trials used for training')
ax.set_ylabel('ROC-AUC')
save(fig, 'size.pdf')

# Figure 3: relabeling the 5,801 trials inside the two larger sets
fig, axes = plt.subplots(1, 2, figsize=(6.9, 4.1), sharey=True)
for ax, pairs, title in zip(axes, ['all', 'within'], ['a    All pairs', 'b    Within phase']):
    y, ticks = 0, []
    for new, old_, name in [('pooled', 'extended_top', 'Extended TOP (60,066 trials)'),
                            ('cto_prob_posted', 'cto_prob', 'CTO (59,870 trials)')]:
        if pairs == 'all':
            ax.text(-0.85, y, name, transform=ax.get_yaxis_transform(), fontsize=8, color=INK, va='center', fontweight='bold')
        for key, view in VIEWS:
            y -= 1
            end = '_oct2024' if key and 'oct2024' in key else ''
            r = (both[key, pairs, f'trees_{new}{end}', f'trees_{old_}{end}'] if key else
                 check[pairs, f'trees_{new}', 'top_label' if old_ == 'extended_top' else f'trees_{old_}'])
            ax.plot([r['ci_low'], r['ci_high']], [y, y], color=BLUE, lw=2, solid_capstyle='round')
            ax.plot([r['delta']], [y], 'o' if key else 's', ms=6.5 if key else 6, color=BLUE, mec='white', mew=1.2, zorder=3)
            ax.text(0.133, y, minus(f"{r['delta']:+.3f}  [{r['ci_low']:.3f}, {r['ci_high']:.3f}]"), va='center', fontsize=7.5,
                    color=INK2)
            ticks.append((y, view))
        y -= 1.5
    ax.axvline(0, color=INK2, lw=0.9, zorder=1)
    ax.set_yticks([t[0] for t in ticks])
    ax.set_yticklabels([t[1] for t in ticks])
    ax.tick_params(axis='y', length=0)
    ax.set_xlim(-0.03, 0.262)
    ax.set_xticks([0, 0.05, 0.1])
    ax.set_ylim(y + 0.9, 0.6)
    ax.set_title(title, fontsize=9, color=INK, loc='left', fontweight='bold')
    ax.set_xlabel('Gain in ROC-AUC from relabeling\n[95% CI]', x=0.36)
    ax.grid(axis='y', visible=False)
save(fig, 'relabel.pdf')

# Figure 4: labels and choice of trials, taken apart
labels3 = [('Estimated\nwithout\np-values', 'trees_extended_top_no_p_w1', 'top_label_no_pvotes_same5801'),
           ('Estimated\nwith\np-values', 'trees_extended_top_w1', 'top_label_same5801'),
           ('Posted\nresult\n', 'trees_pooled', 'endpoint_label_same5801')]
fig, axes = plt.subplots(1, 3, figsize=(6.9, 3.2), sharey=True, gridspec_kw={
    'left': 0.08, 'right': 0.99, 'top': 0.92, 'bottom': 0.3, 'wspace': 0.08})
for ax, (key, learned, title) in zip(axes, [('fresh_endpoint', 'learners_fresh', 'Test (922)'),
                                            ('dev_endpoint', 'learners_dev', 'Development (3,271)'),
                                            (HUMAN, f'learners_{HUMAN}', 'Human-labeled, completed (1,197)')]):
    line = auc(key, 'top_label')
    for j, (c, mark, name) in enumerate([(BLUE, 's', 'All 60,066 trials'), (INK2, 'o', '5,801 trials alone')]):
        vals = [auc(learned if j == 0 else key, m[1 + j]) for m in labels3]
        ax.plot(range(3), vals, color=c, lw=1.8, marker=mark, ms=6, mec='white', mew=1.1, zorder=3 + j, label=name)
        for i, v in enumerate(vals):
            above = v >= auc(key if j == 0 else learned, labels3[i][2 - j])
            # the lines rise from left to right, so a label sits clear of them at the upper left or the lower right
            y = v + (0.003 if above else -0.003)
            y = line + 0.0015 if above and v < line < y + 0.008 else y  # clear of the dashed line too
            ax.text(i + (-0.08 if above else 0.08), y, f'{v:.3f}', zorder=6, fontsize=7,
                    ha='right' if above else 'left', va='bottom' if above else 'top', color='#1f5fae' if j == 0 else INK,
                    bbox={'fc': 'white', 'ec': 'none', 'pad': 0.5})
    ax.axhline(line, color=BLUE, lw=1.0, ls=(0, (4, 3)), zorder=1, label='Extended TOP, original weights')
    ax.set_xticks(range(3))
    ax.set_xticklabels([m[0] for m in labels3], fontsize=7)
    ax.set_xlim(-0.75, 2.7)
    ax.set_title(title, fontsize=8, color=INK2, loc='left')
    ax.grid(axis='x', visible=False)
axes[0].set_ylim(0.615, 0.745)
axes[0].set_ylabel('ROC-AUC')
axes[1].set_xlabel('Label of the 5,801 posted-result trials')
axes[1].legend(loc='upper center', bbox_to_anchor=(0.5, -0.3), ncol=3, fontsize=7.5, handlelength=1.6)
save(fig, 'steps.pdf', tight=False)
for name in ('why', 'gain'):  # figures that these replaced
    (OUT / f'{name}.pdf').unlink(missing_ok=True)

# Supplementary: which of TOP's failures are hard to predict
an = json.load(open(DATA / 'anatomy.json'))['2010']
groups = [('Completed, labeled\na failure', ['completed_fail']), ('Stopped for lack of\nefficacy, or for safety', ['term_eff_safety']),
          ('Stopped for slow\nenrollment', ['term_accrual']), ('Withdrawn before\nenrolling', ['withdrawn']),
          ('Stopped, another or\nno stated reason', ['term_other', 'term_business']), ('Unknown status', ['other_status'])]
total = sum(v['n'] for v in an.values())
fig, ax = plt.subplots(figsize=(4.6, 3.1))
for i, (name, ks) in enumerate(groups):
    y = len(groups) - 1 - i
    for off, v, c, lab in [(0.19, sum(an[k]['n'] for k in ks) / total, NEUTRAL, 'Share of failures'),
                           (-0.19, sum(an[k]['share'] for k in ks), BLUE, 'Share of ranking errors')]:
        ax.barh(y + off, 100 * v, height=0.34, color=c, lw=0, label=lab if i == 0 else None)
        ax.text(100 * v + 1, y + off, f'{100 * v:.0f}%', va='center', fontsize=7, color=INK2)
    # the ROC-AUC of a group made of two is the mean of theirs, weighted by the number of failures
    n = [an[k]['n'] for k in ks]
    ax.text(88, y, f"{np.average([an[k]['auc_vs_success'] for k in ks], weights=n):.2f}", va='center', ha='center',
            fontsize=7.5, color=INK)
ax.text(88, len(groups) - 0.42, 'ROC-AUC against\nsuccesses', va='bottom', ha='center', fontsize=7.5, color=INK2)
ax.set_yticks(range(len(groups)))
ax.set_yticklabels([g[0] for g in groups][::-1])
ax.tick_params(axis='y', length=0)
ax.set_xlim(0, 97)
ax.set_ylim(-0.55, len(groups) - 0.45)
ax.set_xticks([0, 20, 40, 60])
ax.set_xlabel('Share, %', x=0.32)
ax.grid(axis='y', visible=False)
ax.legend(loc='upper center', bbox_to_anchor=(0.3, -0.18), ncol=2, fontsize=7.5, handlelength=1.0, columnspacing=1.0)
save(fig, 'failures.pdf')

# Supplementary: which models benefit
kinds = [('trees', 'Registry model\n(boosted trees)'), ('logistic', 'Logistic regression'), ('forest', 'Random forest'),
         ('text', 'Text-only classifier'), ('trees_hint', "Registry model\non HINT's trials"),
         ('hint_inputs', "Same, with only\nHINT's inputs"), ('hint', 'HINT'), ('spot', 'SPOT'), ('biobert', 'BioBERT\nclassifier')]
fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.7), sharey=True)
for ax, name, title in zip(axes, ['fresh', 'dev'], ['Test trials', 'Development trials']):
    rows = []
    for k, text in kinds:
        if k in ('hint', 'spot'):
            r = row(f'{name}_hint_subset', f'{k}_endpoint', f'{k}_top')
        elif k == 'trees_hint':  # the registry model on the trials that HINT can read
            r = row(f'{name}_hint_subset', 'endpoint_label', 'top_label_no_pool')
        elif k == 'hint_inputs':
            r = row(f'learners_{name}_hint_subset', 'hint_inputs_endpoint', 'hint_inputs_top')
        elif k == 'biobert':
            r = row(f'{name}_endpoint', 'biobert_endpoint', 'biobert_top')
        else:
            r = row(f'learners_{name}', f'{k}_endpoint', f'{k}_top')
        rows.append((text, r['delta'], r['ci_low'], r['ci_high'], k in ('trees', 'logistic', 'forest', 'text', 'trees_hint', 'hint_inputs')))
    interval_rows(ax, rows, (-0.085, 0.2))
    ax.axhline(2.5, color=AXIS, lw=0.8, ls=(0, (4, 3)), zorder=0)
    ax.set_xticks([-0.05, 0, 0.05, 0.1])
    ax.set_title(title, fontsize=8.5, color=INK2, loc='left')
    ax.set_xlabel('Change in ROC-AUC [95% CI]')
save(fig, 'learners.pdf')

# Supplementary: what TOP's label follows among completed trials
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
    for xi, p in zip(xs, ['I', 'II', 'III']):  # the trials for which the signal gives an answer
        ax.text(xi, 0.458, f"{la[p][k]['n']:,}", ha='center', va='bottom', fontsize=6.5, color=MUTED)
ax.set_xticks(range(3))
ax.set_xticklabels([f"Phase {p}\n({la[p]['n_completed']:,} completed trials)" for p in ['I', 'II', 'III']])
ax.set_ylim(0.45, 0.92)
ax.set_xlim(-0.5, 2.5)
ax.set_ylabel("ROC-AUC against TOP's label")
ax.axhline(0.5, color=AXIS, lw=0.9)
ax.legend(loc='upper left', ncol=3, fontsize=7.5, bbox_to_anchor=(0, 1.12), handlelength=1.2, columnspacing=1.2)
ax.grid(axis='x', visible=False)
save(fig, 'label_agreement.pdf')

# Supplementary: the main comparison under every check
checks = [('fresh_endpoint', 'endpoint_label', 'top_label', 'Main result'),
          ('fresh_label_superiority', 'endpoint_label_superiority', 'top_label', 'Superiority analyses only'),
          ('fresh_label_first', 'endpoint_label_first', 'top_label', 'First reported analysis'),
          ('fresh_below_025', 'endpoint_label', 'top_label', 'p-value below 0.025'),
          ('fresh_divided_alpha', 'endpoint_label', 'top_label', '0.05 divided by the number of analyses'),
          ('fresh_label_all_primary', 'endpoint_label', 'top_label', 'Every tested primary outcome must pass'),
          ('fresh_one_analysis', 'endpoint_label', 'top_label', 'Trials with a single analysis'),
          ('fresh_completed_only', 'endpoint_label', 'top_label', 'Completed trials'),
          ('fresh_randomized_superiority', 'endpoint_label', 'top_label', 'Randomized superiority trials'),
          ('fresh_endpoint', 'endpoint_label_sanitize_all', 'top_label_sanitize_all', 'Sentences added after registration removed'),
          ('fresh_endpoint', 'endpoint_label_no_outcomes', 'top_label_no_outcomes', 'No outcome fields')]
fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.9), sharey=True)
for ax, group, title in zip(axes, ['all', 'within'], ['All pairs', 'Within phase']):
    rows = [(f"{name} ({r['n']})", r['delta'], r['ci_low'], r['ci_high'], name == 'Main result')
            for name, r in [(name, row(k, m, b, group)) for k, m, b, name in checks]]
    interval_rows(ax, rows, (-0.012, 0.215))
    ax.set_title(title, fontsize=8.5, color=INK2, loc='left')
    ax.set_xticks([0, 0.05, 0.1])
    ax.set_xlabel('Difference in ROC-AUC [95% CI]')
save(fig, 'checks.pdf')
print('figures ->', sorted(p.name for p in OUT.glob('*.pdf')))
