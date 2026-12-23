"""The paper's tables, written to tables/*.tex from figdata/results.json and figdata/benchmark_labels.json.

    python writeups/primary_endpoint/make_tables.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / 'tables'
OUT.mkdir(exist_ok=True)
R = json.load(open(HERE / 'figdata' / 'results.json'))
B = json.load(open(HERE / 'figdata' / 'benchmark_labels.json'))
END, EXT, TOP, CTO = 'endpoint_label', 'top_label', 'top_label_no_pool', 'cto_label'
SAME, ALLT = 'top_label_no_pvotes_same5801', 'top_label_no_pvotes'
# CTO's label is used in three ways: its probability as it is, and cut at 0.75 or 0.5. The main tables show the one that
# does best on the development trials.
CTO_WAYS = {'cto_prob': "CTO's probability", 'cto_075': "CTO's probability cut at 0.75", 'cto': "CTO's 0/1 label (cut at 0.5)"}
CTO_MAIN = max(CTO_WAYS, key=lambda k: next(r['auc_baseline'] for r in R['learners_dev'] if (
    r['model'], r['baseline'], r['phase']) == ('trees_endpoint', f'trees_{k}', 'all')))


def row(key, model, baseline, phase='all'):
    return next(r for r in R[key] if (r['model'], r['baseline'], r['phase']) == (model, baseline, phase))


def auc(key, model, phase='all'):
    """The ROC-AUC of one model in a set, from whichever comparison row holds it."""
    for r in R[key]:
        for side in ('model', 'baseline'):
            if r[side] == model and r['phase'] == phase:
                return r[f'auc_{side}']
    raise KeyError((key, model, phase))


def refit(name, baseline, pairs='all'):
    return next(r for r in R['refits']['both_sources']
                if r['set'] == name and r['pairs'] == pairs and r['baseline'] == baseline)


def num(x):
    return f'{x:.3f}'.replace('-', '$-$')


def signed(x):
    return ('+' if x >= 0 else '$-$') + f'{abs(x):.3f}'


def gain(r):
    return f"{signed(r['delta'])} [{num(r['ci_low'])}, {num(r['ci_high'])}]"


def ci(r):
    return f"[{num(r['ci_low'])}, {num(r['ci_high'])}]"


def write(name, spec, head, body):
    """head and body are lists of rows; a row is a list of cells, or a string that goes in as it is."""
    lines = [r if isinstance(r, str) else ' & '.join(r) + r' \\' for r in head + [r'\midrule'] + body]
    text = '\n'.join([rf'\begin{{tabular}}{{{spec}}}', r'\toprule', *lines, r'\bottomrule', r'\end{tabular}', ''])
    (OUT / f'{name}.tex').write_text(text)


# Table 1: the training sets
est = f"{B['extended_top_estimated']['trials']:,}"
write('sets', 'lrll', [['Training set', 'Trials', 'Source of the label', 'Weight']], [
    ['TOP', f"{B['top']['trials']:,}", 'Curated by hand', '1'],
    ['CTO', f"{B['cto']['trials']:,}", "CTO's probability of success, as a soft label" if CTO_MAIN == 'cto_prob' else CTO_WAYS[CTO_MAIN], '1'],
    ['Extended TOP (ours)', f"{B['extended_top']['trials']:,}", f"Curated label for the {B['top']['trials']:,} in TOP", '1'],
    ['', '', f"Our estimate of TOP's label for the other {est}", '0.25'],
    ['Posted results', f"{B['endpoint_trials']:,}", 'Posted primary p-value below 0.05', '1']])

# Table 2: one model, every training set and every set of trials scored. The intervals are in Figures 2 and 3.
O, FO, FR, JUDGED = '_oct2024', 'fresh_oct2024', 'fresh_oct2024_running', 'human_completed_no_endpoint_label'
COLS = [('fresh', 'all'), ('fresh', 'within'), (FO, 'all'), (FO, 'within'), (FR, 'all'), (FR, 'within'), ('dev', 'all'),
        ('dev', 'within'), (JUDGED, 'all'), (JUDGED, 'within'), (None, 'all')]


def arm(s, k):
    """The name of the registry model trained on set k and scored on test set s."""
    return f"trees_{k}{O if s in (FO, FR) else ''}"


def verdict_auc(k):
    """The ROC-AUC of the registry model trained on set k against the verdicts of the label check."""
    names = {f'trees_{k}', {'endpoint': END, 'extended_top': EXT, 'top': TOP}.get(k)}
    return next(r[f'auc_{side}'] for r in R['label_check']['models'] for side in ('model', 'baseline')
                if (r['sample'], r['target'], r['phase']) == ('all', 'published', 'all') and r[side] in names)


kinds = [('TOP', 'top', B['top']['trials']), ('CTO', CTO_MAIN, B['cto']['trials']),
         ('Extended TOP', 'extended_top', B['extended_top']['trials']), ('Posted results', 'endpoint', B['endpoint_trials']),
         ('CTO, relabeled', f'{CTO_MAIN}_posted', B['cto']['trials']),
         ('Extended TOP, relabeled', 'pooled', B['extended_top']['trials'])]
V = {k: [auc(f'learners_{s}', arm(s, k), p) if s else verdict_auc(k) for s, p in COLS] for _, k, _ in kinds}
top_score = [max(round(v[i], 3) for v in V.values()) for i in range(len(COLS))]
body = []
for name, k, n in kinds:
    if k == f'{CTO_MAIN}_posted':
        body.append(r'\addlinespace')
    body.append([name, f'{n:,}', *[rf'\textbf{{{num(x)}}}' if round(x, 3) == b else num(x) for x, b in zip(V[k], top_score)]])
phase_alone = {None: R['label_check']['phase_only_auc'], **{s: R['extra'][s]['phase_only_auc'] for s, _ in COLS if s}}
body += [r'\addlinespace', ['Phase alone', '--', *[num(phase_alone[s]) if p == 'all' else '0.500' for s, p in COLS]]]
heads = [('Test,\\\\current records', 'fresh'), ('Test,\\\\archived records', FO), ('Under way,\\\\archived records', FR),
         ('Development', 'dev'), ('Human-labeled,\\\\completed', JUDGED)]
count = {s: row(f'learners_{s}', arm(s, 'endpoint'), arm(s, 'cto'))['n'] for _, s in heads}
write('main', 'lr' + 'c' * len(COLS),
      [['', '', *[rf'\multicolumn{{2}}{{c}}{{\shortstack{{{h}\\({count[s]:,})}}}}' for h, s in heads],
        rf"\shortstack{{Verdicts\\({R['label_check']['all']['n']})}}"],
       ''.join(rf'\cmidrule(lr){{{c}-{c + 1}}}' for c in range(3, 13, 2)) + r'\cmidrule(lr){13-13}',
       ['Training set', 'Size', *['All' if p == 'all' else 'Within' for _, p in COLS]]], body)

# Supplementary table: what the trials of each set look like (characteristics.py)
C = json.load(open(HERE / 'figdata' / 'characteristics.json'))
body = []
for name in ['TOP', *(k for k in C if k != 'TOP')]:
    c = C[name]
    low, mid, high = c['start_year']
    body.append([name, f"{c['trials']:,}", *[f'{100 * c[k]:.0f}' for k in ['success', 'phase_I', 'phase_II', 'phase_III']],
                 f'{mid} ({low}--{high})', *[f'{100 * c[k]:.0f}' for k in [
                     'randomized', 'single_group', 'open_label', 'industry', 'biologic', 'oncology', 'completed']]])
    if name == 'Posted results':
        body.append(r'\addlinespace')
write('characteristics', 'lrcccccccccccc',
      [['', '', 'Success,', r'\multicolumn{3}{c}{Phase, \%}', '', 'Randomized,', 'Single', 'Open', 'Industry', 'Biologic,', 'Cancer,', 'Completed,'],
       r'\cmidrule(lr){4-6}',
       ['Set', 'Entries', r'\%', 'I', 'II', 'III', 'Start year', r'\%', r'group, \%', r'label, \%', r'sponsor, \%', r'\%', r'\%',
        r'\%']], body)

# Results by phase
body = []
for title, key in [('Test trials, current records', 'fresh'), ('Test trials, archived records', FO),
                   ('Under way, archived records', FR), ('Development trials', 'dev')]:
    body.append(rf'\multicolumn{{9}}{{l}}{{\emph{{{title}}}}} \\')
    for p in ['I', 'II', 'III']:
        if not any(x['phase'] == p for x in R[f'learners_{key}']):  # too few trials to score
            continue
        c, t, e = [row(f'learners_{key}', arm(key, 'endpoint'), arm(key, k), p) for k in [CTO_MAIN, 'top', 'extended_top']]
        body.append([f'Phase {p}', f"{e['n']:,}", *[num(x['auc_baseline']) for x in (t, c, e)], num(e['auc_model']), gain(t), gain(c), gain(e)])
    body.append(r'\addlinespace')
write('phase', 'lrccccccc',
      [['', '', r'\multicolumn{4}{c}{ROC-AUC by training set}', r'\multicolumn{3}{c}{Posted results minus}'],
       r'\cmidrule(lr){3-6}\cmidrule(lr){7-9}',
       ['', 'Trials', 'TOP', 'CTO', 'Ext.\\ TOP', 'Posted', 'TOP', 'CTO', 'extended TOP']], body[:-1])

# Every label on every set of training trials
sets = [('fresh', 'all'), ('fresh', 'within'), ('dev', 'all'), ('dev', 'within'), (JUDGED, 'all')]
rand = [R['refits']['mean_auc'][f'{s} random'][p] for s in ['fresh', 'dev'] for p in ['all', 'within']]


def scores(m):
    """The five ROC-AUCs of one model, from the table of its kind."""
    if m == TOP:
        m = 'trees_top'
    return [auc((f'learners_{s}' if m.startswith('trees') else s if s == JUDGED else f'{s}_endpoint'), m, p) for s, p in sets]


NOP, WITHP, POST = 'estimated without p-values', 'estimated with p-values', 'posted results'
W = '0.25'
body = []
for title, group in [
        (f"Extended TOP ({B['extended_top']['trials']:,} trials), by the label and weight of its 5,801 posted-result trials", [
            (NOP, W, ALLT), (NOP, '1', 'trees_extended_top_no_p_w1'), (WITHP, W, EXT), (WITHP, '1', 'trees_extended_top_w1'),
            (WITHP, '5', 'trees_extended_top_w5'), (POST, W, 'trees_pooled_same_weight'), (POST, '1', 'trees_pooled'),
            (POST, '5', 'trees_pooled_x5'), (POST + ' for the 4,043 outside TOP only', '1', 'trees_pooled_outside'),
            (WITHP + ', all 60,066 trials at weight 1', '1', 'trees_extended_top_flat')]),
        ('The 5,801 posted-result trials alone', [
            ("CTO's 0/1 label", '1', f'{CTO}_same5801'), ("CTO's probability", '1', 'trees_cto_prob_same5801'),
            ("CTO's probability cut at 0.75", '1', 'trees_cto_075_same5801'), (NOP, '1', SAME), (WITHP, '1', f'{EXT}_same5801'),
            ('posted results for the 1,758 in TOP only', '1', 'endpoint_on_top_same5801'),
            ('posted results for the 4,043 outside TOP only', '1', 'endpoint_on_pool_same5801'), (POST, '1', END)]),
        ('The 1,758 posted-result trials in TOP', [
            ("TOP's label", '1', f'{EXT}_same1758'), (POST, '1', f'{END}_same1758')]),
        ('Other sets of trials', [
            ('5,801 random trials of extended TOP, ' + NOP, '1', None),
            (f"{B['extended_top_completed']['trials']:,} completed trials of extended TOP, {NOP}", W, f'{ALLT}_completed'),
            (f"{B['extended_top_completed']['trials']:,} completed trials of extended TOP, {WITHP}", W, f'{EXT}_completed'),
            (f"TOP ({B['top']['trials']:,} trials), TOP's label", '1', TOP),]),
        (f"CTO ({B['cto']['trials']:,} trials)", [
            *[(CTO_WAYS[k], '1', f'trees_{k}') for k in CTO_WAYS],
            ("CTO's label as its notebook builds it", '1', 'trees_cto_notebook'),
            ("CTO's probability, completed trials only", '1', 'trees_cto_prob_completed'),
            ("CTO's probability cut at 0.75, completed trials only", '1', 'trees_cto_075_completed'),
            ("CTO's probability, posted results for the 5,801", '1', 'trees_cto_prob_posted'),
            ("CTO's 0/1 label, posted results for the 5,801", '1', 'trees_cto_posted'),
            ("CTO's probability, all other trials at weight 0.25", '1', 'trees_cto_prob_light'),
            ("CTO's probability, posted results for the 5,801, all other trials at weight 0.25", '1',
             'trees_cto_prob_posted_light')])]:
    body.append(rf'\multicolumn{{7}}{{l}}{{\emph{{{title}}}}} \\')
    for lab, w, m in group:
        v = [*rand, None] if m is None else scores(m)
        body.append([r'\quad ' + lab[0].upper() + lab[1:], w, *['--' if x is None else num(x) for x in v]])
    body.append(r'\addlinespace')
write('split', 'lcccccc',
      [['', 'Weight of', r'\multicolumn{2}{c}{Test (922)}', r'\multicolumn{2}{c}{Development (3,271)}', 'Human-labeled completed (1,197)'],
       r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-7}',
       ['Training trials and label', 'the 5,801', 'All pairs', 'Within phase', 'All pairs', 'Within phase', 'All pairs']], body[:-1])

# More weight and posted results for the 5,801 trials within extended TOP, in both orders
retrained = {(r['set'], r['model'], r['baseline']): r for r in R['refits']['both_sources'] if r['pairs'] == 'all'}
body = []
for name, key in [('Test, current records', 'fresh'), ('Test, archived records', FO), ('Under way, archived records', FR),
                  ('Development', 'dev'), ('Human-labeled completed', JUDGED)]:
    e, w, lab, p, alone = (arm(key, x) for x in ['extended_top', 'extended_top_w1', 'pooled_same_weight', 'pooled', 'endpoint'])
    steps = [(w, e), (p, w), (lab, e), (p, lab), (p, e), (alone, w)]
    test = [row(f'learners_{key}', *x) for x in steps]
    body += [[f"{name} ({test[0]['n']:,})", num(auc(f'learners_{key}', e)), *[signed(x['delta']) for x in test]],
             [r'\quad 95\% CI, trials scored', '', *[ci(x) for x in test]],
             [r'\quad 95\% refit interval', '',
              *[ci(retrained[key, *x]) if (key, *x) in retrained else '--' for x in steps]], r'\addlinespace']
write('pooled', 'lccccccc',
      [['', 'Extended', r'\multicolumn{2}{c}{Weight first}', r'\multicolumn{2}{c}{Labels first}', 'Both', '5,801 alone minus ext.\\ TOP'],
       r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}',
       ['Trials scored', 'TOP', 'Weight', 'Then labels', 'Labels', 'Then weight', 'changes', 'at full weight, own labels']], body[:-1])

# The refit intervals, centered on the models trained on the full sets (as in the paper) and on the mean of the refits
body = []
for title, new, old in [('Posted results minus TOP', 'endpoint', 'top'), ("Posted results minus CTO's probability", 'endpoint', CTO_MAIN),
                        ('Posted results minus extended TOP', 'endpoint', 'extended_top'),
                        ('Extended TOP, relabeled minus original', 'pooled', 'extended_top'),
                        ("CTO's probability, relabeled minus original", f'{CTO_MAIN}_posted', CTO_MAIN)]:
    body.append(rf'\multicolumn{{7}}{{l}}{{\emph{{{title}}}}} \\')
    for name, key in [('Test, current records', 'fresh'), ('Test, archived records', FO), ('Under way, archived records', FR),
                      ('Development', 'dev'), ('Human-labeled completed', JUDGED)]:
        cells = []
        for pairs in ('all', 'within'):
            names = [(arm(key, new), arm(key, old))]
            if new == 'endpoint':  # on the test and development sets these models have their first names
                names.append((END, {'extended_top': EXT, 'top': TOP}.get(old)))
            r = next(x for x in R['refits']['both_sources']
                     if (x['set'], x['pairs']) == (key, pairs) and (x['model'], x['baseline']) in names)
            half, mean = (r['ci_high'] - r['ci_low']) / 2, r['mean_over_refits']
            cells += [gain(r), signed(mean), f'[{num(mean - half)}, {num(mean + half)}]']
        body.append([r'\quad ' + name, *cells])
    body.append(r'\addlinespace')
write('centered', 'lcccccc',
      [['', r'\multicolumn{3}{c}{All pairs}', r'\multicolumn{3}{c}{Within phase}'], r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
       ['Trials scored', 'Difference [95\\% CI]', 'Mean of refits', '95\\% CI around the mean'] + ['Difference [95\\% CI]', 'Mean of refits', '95\\% CI around the mean']],
      body[:-1])

# Every model on every kind of label
cross = {(c['set'], c['label'], c['model']): c for c in R['cross']}
cols = [('fresh', 'label'), ('dev', 'label'), ('dev', 'cto_label'), ('human', 'human_label'),
        ('human completed', 'human_label'), ('human completed, no endpoint label', 'human_label')]
body = []
kinds = [('TOP', 'trees_top'), ("CTO's 0/1 label", CTO), ("CTO's probability", 'trees_cto_prob'), ('Extended TOP', EXT),
         ('Posted results', END), ("CTO's probability, relabeled", 'trees_cto_prob_posted'),
         ('Extended TOP, relabeled', 'trees_pooled')]
for name, m in kinds:
    v = [cross[(s, lab, m)]['auc'] for s, lab in cols]
    best = [max(cross[(s, lab, k)]['auc'] for _, k in kinds) for s, lab in cols]
    body.append([name, *[rf'\textbf{{{num(x)}}}' if x == b else num(x) for x, b in zip(v, best)]])
write('cross', 'lcccccc',
      [['', r'\multicolumn{2}{c}{Posted-result label}', "CTO's 0/1 label", r'\multicolumn{3}{c}{Human label}'],
       r'\cmidrule(lr){2-3}\cmidrule(lr){4-4}\cmidrule(lr){5-7}',
       ['Training set', 'Test', 'Development', 'Development', 'All', 'Completed', 'Completed, no'],
       ['', '', '', '', '', '', 'posted p-value'],
       ['', *[f"({cross[(s, lab, END)]['n']:,})" for s, lab in cols]]], body)

# Other learning algorithms
names = [('trees', 'Registry model (boosted trees)'), ('logistic', 'Logistic regression'), ('forest', 'Random forest'),
         ('text', 'Text-only classifier')]
body = []
for title, key, end in [('Test trials, current records', 'fresh', ''), ('Test trials, archived records', FO, O),
                        ('Under way, archived records', FR, O), ('Development trials', 'dev', ''),
                        ('Human-labeled completed trials', 'human_completed_no_endpoint_label', '')]:
    body.append(rf"\multicolumn{{8}}{{l}}{{\emph{{{title} ({R[f'learners_{key}'][0]['n']:,})}}}} \\")
    for k, name in names:
        a, b = (row(f'learners_{key}', f'{k}_endpoint{end}', f'{k}_{arm}{end}') for arm in ['top', 'extended_top'])
        c = row(f'learners_{key}', f'{k}_endpoint{end}', f'{k}_{CTO_MAIN}{end}')
        body.append([name, num(a['auc_baseline']), num(c['auc_baseline']), num(b['auc_baseline']), num(b['auc_model']),
                     gain(a), gain(c), gain(b)])
    body.append(r'\addlinespace')
write('learners', 'lccccccc',
      [['', r'\multicolumn{4}{c}{ROC-AUC by training set}', r'\multicolumn{3}{c}{Posted results minus}'],
       r'\cmidrule(lr){2-5}\cmidrule(lr){6-8}',
       ['Model', 'TOP', 'CTO', 'Ext.\\ TOP', 'Posted', 'TOP', 'CTO', 'extended TOP']], body[:-1])

# Relabeling the two larger sets, for every algorithm
body = []
for title, key, end in [('Test trials, current records', 'fresh', ''), ('Test trials, archived records', FO, O),
                        ('Under way, archived records', FR, O), ('Development trials', 'dev', ''),
                        ('Human-labeled completed trials', JUDGED, '')]:
    body.append(rf"\multicolumn{{7}}{{l}}{{\emph{{{title} ({R[f'learners_{key}'][0]['n']:,})}}}} \\")
    for k, name in names:
        body.append([name, *[x for new, before in [('pooled', 'extended_top'), (f'{CTO_MAIN}_posted', CTO_MAIN)]
                             for r in [row(f'learners_{key}', f'{k}_{new}{end}', f'{k}_{before}{end}')]
                             for x in (num(r['auc_baseline']), num(r['auc_model']), gain(r))]])
    body.append(r'\addlinespace')
write('relabel_learners', 'lcccccc',
      [['', r'\multicolumn{3}{c}{Extended TOP}', r'\multicolumn{3}{c}{CTO}'], r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
       ['Model', 'Before', 'Relabeled', 'Change', 'Before', 'Relabeled', 'Change']], body[:-1])

# The published models
body = []
for title, key, ms in [('Test trials with HINT inputs', 'fresh_hint_subset', ['hint', 'spot', 'biobert', None]),
                       ('All test trials', 'fresh_endpoint', ['biobert', None]),
                       ('Development trials with HINT inputs', 'dev_hint_subset', ['hint', 'spot', 'biobert', None]),
                       ('All development trials', 'dev_endpoint', ['biobert', None])]:
    body.append(rf"\multicolumn{{7}}{{l}}{{\emph{{{title} ({R[key][0]['n']:,})}}}} \\")
    names = [({'hint': 'HINT', 'spot': 'SPOT', 'biobert': 'BioBERT classifier', None: 'Registry model'}[m], key,
              (f'{m}_endpoint', f'{m}_top') if m else (END, TOP)) for m in ms]
    # the registry model with the inputs that HINT is given, on the same trials
    names.append(("Registry model, HINT's inputs", f"learners_{key.replace('_endpoint', '')}", ('hint_inputs_endpoint', 'hint_inputs_top')))
    for name, k, pair in names:
        body.append([name, *[x for p in ['all', 'within'] for g in [row(k, *pair, p)]
                             for x in (num(g['auc_baseline']), num(g['auc_model']), gain(g))]])
    if 'hint' in ms:  # both models on the 3,414 posted-result trials that HINT can read
        for name, m in [('Registry model, 3,414 trials', f'{END}_hint3414'),
                        ("Registry model, HINT's inputs, 3,414 trials", f'{END}_hint_inputs')]:
            body.append([name, *[x for p in ['all', 'within'] for x in ('--', num(auc(key, m, p)), '--')]])
    body.append(r'\addlinespace')
write('models', 'lcccccc',
      [['', r'\multicolumn{3}{c}{All pairs}', r'\multicolumn{3}{c}{Within phase}'],
       r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
       ['', 'TOP', 'Posted', 'Posted minus TOP', 'TOP', 'Posted', 'Posted minus TOP']], body[:-1])

# The models against published outcomes
first, second = [], []
for s, name in [('all', 'All trials with a verdict'), ('test set', r'\quad test trials'), ('first 100', r'\quad first 100 drawn'),
                ('added 120', r'\quad 120 added later')]:
    h, posted = ({(r['model'], r['baseline']): r for r in R['label_check']['models']
                  if (r['sample'], r['phase'], r['target']) == (s, 'all', target)} for target in ['published', 'endpoint label'])
    c = f'trees_{CTO_MAIN}'
    first.append([name, str(h[END, EXT]['n']), *[num(x) for x in (
        h[END, TOP]['auc_baseline'], h[END, c]['auc_baseline'], h[f'{c}_posted', c]['auc_model'], h[END, EXT]['auc_baseline'],
        h['trees_pooled', EXT]['auc_model'], h[END, EXT]['auc_model'])]])
    second.append([name, '', *[gain(h[x]) for x in [(END, TOP), (END, c), (END, EXT), (f'{c}_posted', c), ('trees_pooled', EXT)]],
                   gain(posted[END, EXT])])
heading = [r'\addlinespace', ['', '', r'\multicolumn{3}{c}{Posted results minus}', r'\multicolumn{2}{c}{Gain from relabeling}',
                              'Posted minus ext.\\ TOP,'], r'\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-8}',
           ['', '', 'TOP', 'CTO', 'Ext.\\ TOP', 'CTO', 'Ext.\\ TOP', 'scored by posted results'], r'\midrule']
write('published', 'lrcccccc',
      [['', '', r'\multicolumn{6}{c}{ROC-AUC by training set}'], r'\cmidrule(lr){3-8}',
       ['', 'Trials', 'TOP', 'CTO', 'CTO, relabeled', 'Ext.\\ TOP', 'Ext.\\ TOP, relabeled', 'Posted']], first + heading + second)
# Later trials added to the training sets
body = []
for title, group in [('The 5,801 posted-result trials', [('Posted results', 'endpoint'), ("Extended TOP's labels", 'same5801')]),
                     ('With the 3,271 development trials added', [
                         ('Posted results', 'endpoint_later'), ("Extended TOP's labels", 'extended_top_later_same'),
                         ("CTO's probability", 'cto_prob_later_same'), ("CTO's 0/1 label", 'cto_later_same')]),
                     ('Extended TOP', [('As in the main comparison', 'extended_top'),
                                       ('With 40,255 later trials added', 'extended_top_later')]),
                     ("CTO's probability", [('As in the main comparison', 'cto_prob'),
                                            ('With its later trials added', 'cto_prob_later')])]:
    body.append(rf'\multicolumn{{6}}{{l}}{{\emph{{{title}}}}} \\')
    for lab, k in group:
        v = [auc(f'{s}_endpoint' if s == 'fresh' else s, f'{EXT}_same5801', p) if k == 'same5801' and s in ('fresh', JUDGED)
             else None if k == 'same5801' else auc(f'learners_{s}', arm(s, k), p)
             for s, p in [('fresh', 'all'), ('fresh', 'within'), (FO, 'all'), (FO, 'within'), (JUDGED, 'all')]]
        body.append([r'\quad ' + lab, *['--' if x is None else num(x) for x in v]])
    body.append(r'\addlinespace')
write('later', 'lccccc',
      [['', r'\multicolumn{2}{c}{Test, current (922)}', r'\multicolumn{2}{c}{Test, archived (910)}', 'Human-labeled completed (1,197)'],
       r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-6}',
       ['Training trials and label', 'All pairs', 'Within phase', 'All pairs', 'Within phase', 'All pairs']], body[:-1])
# The comparisons named in the two protocols. The last column holds the results as first scored, before the
# corrections described in Methods: 924 trials, and 277 for HINT (from the note of 23 November, see note/).
hint = 'fresh_hint_subset'
write('protocol', 'llrcc',
      [['Comparison', 'Protocol', 'Trials', 'Difference', 'As first scored']], [
          [name, date, f"{x['n']:,}", gain(x), first] for name, date, x, first in [
              ('Registry model: posted results minus extended TOP', '30 October', row('fresh_endpoint', END, EXT), '+0.035 [0.008, 0.060] (924)'),
              ('Registry model on posted results minus HINT on TOP', '30 October', row(hint, END, 'hint_top'),
               '+0.159 [0.095, 0.225] (277)'),
              ('Registry model minus HINT, both on posted results', '21 November', row(hint, END, 'hint_endpoint'),
               '+0.171 [0.109, 0.231] (277)'),
              ('HINT: posted results minus TOP', '21 November', row(hint, 'hint_endpoint', 'hint_top'),
               '+0.005 [$-$0.050, 0.057] (277)')]])
print('tables ->', sorted(p.name for p in OUT.glob('*.tex')))
