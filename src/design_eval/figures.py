"""Original study figures. Coordinates come from the saved summary and paired rows."""
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from .study import FAMILIES

NAMES = {'claude': 'Claude', 'codex': 'Codex', 'gemini': 'Gemini'}
BLUE, ORANGE, INK = '#20628a', '#a64d17', '#23333e'


def control_figure(path, pairs, controls):
    fig = Figure(figsize=(8, 5), layout='constrained')
    FigureCanvasAgg(fig)
    table, rates = fig.subplots(1, 2, gridspec_kw={'width_ratios': [1.2, 1]})
    fig.suptitle('Judges flagged every planted error on the held-out controls', fontsize=15, color=INK)
    table.set_title('Paired target decisions', loc='left')
    table.set_xticks(range(3), [NAMES[f] for f in FAMILIES])
    table.xaxis.tick_top()
    table.set_yticks(range(len(pairs)), [p['pair_id'].replace('test-', '') + '   ' + p['target']
                                        for p in pairs], fontsize=9)
    table.set_ylim(len(pairs)-0.5, -0.5)
    table.set_xlim(-0.5, 2.5)
    for i, pair in enumerate(pairs):
        if i % 2 == 0:
            table.axhspan(i-.5, i+.5, color='#edf2f4')
        for j, judge in enumerate(FAMILIES):
            cells = pair['judges'][judge]
            flags = [int(cells[v]['label'] == 0) for v in ('damaged', 'compliant')]
            table.text(j, i, f'{flags[0]} / {flags[1]}', va='center', ha='center', fontsize=9)
    table.set_xlabel('Error / compliant mate    ·    1 = flagged', fontsize=9)
    table.tick_params(length=0)
    rates.set_title('Flag rate and exact 95% interval', loc='left')
    rates.set_yticks(range(3), [NAMES[f] for f in FAMILIES])
    rates.set_ylim(2.55, -.55)
    for i, judge in enumerate(FAMILIES):
        stats = controls[judge]
        for key, ci, offset, color, marker, name in (
            ('detections', 'detection_interval', -.12, BLUE, 'o', 'Planted error'),
            ('false_alarms', 'false_alarm_interval', .12, ORANGE, 's', 'Compliant mate')):
            value = stats[key] / stats['expected_per_variant']
            low, high = stats[ci]
            rates.errorbar(value, i+offset, xerr=[[value-low], [high-value]], fmt=marker,
                           capsize=4, color=color, label=name if i == 0 else None)
    rates.set_xlim(-.06, 1.06)
    rates.set_xticks([0, .25, .5, .75, 1])
    rates.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    rates.grid(axis='x', alpha=.18)
    rates.legend(loc='lower center', bbox_to_anchor=(.5, -.24), ncol=2, fontsize=8, frameon=False)
    for ax in (rates, table):
        ax.spines[:].set_visible(False)
    fig.savefig(path, dpi=180)


def checklist_figure(path, effects, bootstrap):
    fig = Figure(figsize=(7.2, 4.8), layout='constrained')
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.set_title('Checklist effects varied across the twelve papers', loc='left', fontsize=15, color=INK)
    rows = sorted(effects, key=lambda r: (r['field'], r['paper_id']))
    for i, row in enumerate(rows):
        value = row['difference']
        color = BLUE if row['field'] == 'forecasting' else ORANGE
        ax.hlines(i, 0, value, colors=color, linewidth=2)
        ax.plot(value, i, 'o', color=color)
    y_mean = len(rows) + .5
    value = bootstrap['mean']
    low, high = bootstrap['interval']
    ax.errorbar(value, y_mean, xerr=[[value-low], [high-value]], fmt='D', color=INK, capsize=4)
    ax.set_yticks([*range(len(rows)), y_mean], [*(r['paper_id'] for r in rows), 'Mean (95% interval)'])
    ax.invert_yaxis()
    ax.axvline(0, color='#697983', linestyle='--', linewidth=.9)
    ax.set_xlabel('Checklist minus plain (audit index points)')
    ax.spines[:].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', alpha=.15)
    fig.savefig(path, dpi=180)
