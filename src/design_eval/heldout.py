"""Held-out descriptive analyses on the frozen design, rating and control cells."""
from collections import Counter, defaultdict
from itertools import combinations, product
from statistics import StatisticsError, correlation, mean
import re

import numpy as np

from .analysis import audit_index, concordance
from .common import Blocked, read_json
from .study import CHECKS, FAMILIES, control_text, evidence_alignment

RESOURCES = ('datasets', 'baselines', 'metrics')
CONDITIONS = ('plain', 'checklist')


def ordinal_agreement(pairs):
    """Cohen's kappa with absolute category distance (linear weights)."""
    counts = [[0] * 3 for _ in range(3)]
    for left, right in pairs:
        counts[left][right] += 1
    n = len(pairs)
    observed = sum(abs(i - j) for i, j in pairs)
    marginal_distance = sum(abs(i - j) * sum(counts[i]) * sum(row[j] for row in counts)
                            for i in range(3) for j in range(3))
    exact = sum(counts[i][i] for i in range(3))
    return {'n': n, 'matrix_0_1_2': counts, 'exact': exact, 'exact_fraction': exact / n,
            'linear_kappa': 1 - observed * n / marginal_distance if marginal_distance else None}


def condition_means(rows, value):
    means = {c: mean(value(r) for r in rows if r['condition'] == c) for c in CONDITIONS}
    return {**means, 'checklist_minus_plain': means['checklist'] - means['plain']}


def length_score_correlations(rows):
    """Describe the post-hoc word count association for each outside judge."""
    def pearson(words, scores):
        try:
            return correlation(words, scores)
        except StatisticsError:
            return None  # Constant margins or fewer than two observations.

    results = {}
    for judge in FAMILIES:
        all_words, all_scores = [], []
        centered_words, centered_scores = [], []
        groups = {}
        for generator in FAMILIES:
            group = [r for r in rows if r['generator'] == generator and judge in r['cross']]
            if not group:
                continue
            words = [r['words'] for r in group]
            scores = [r['cross'][judge]['index'] for r in group]
            groups[generator] = {'n': len(group), 'r': pearson(words, scores)}
            all_words.extend(words)
            all_scores.extend(scores)
            mean_words, mean_score = mean(words), mean(scores)
            centered_words.extend(w - mean_words for w in words)
            centered_scores.extend(s - mean_score for s in scores)
        results[judge] = {'n': len(all_words), 'pooled_r': pearson(all_words, all_scores),
                          'generator_centered_r': pearson(centered_words, centered_scores),
                          'by_generator': groups}
    return results


def paper_draws(rows, rng, count):
    """Resample papers within field, retaining all rows for each sampled paper."""
    strata = defaultdict(lambda: defaultdict(list))
    for row in rows:
        strata[row['field']][row['paper_id']].append(row)
    blocks = [list(papers.values()) for papers in strata.values()]
    for _ in range(count):
        sample = []
        for papers in blocks:
            for i in rng.integers(len(papers), size=len(papers)):
                sample.extend(papers[i])
        yield sample


def sensitivity_intervals(rows, seed=5063, draws=2000):
    def interval(values):
        defined = [v for v in values if v is not None]
        return {'interval': np.quantile(defined, [.025, .975]).tolist() if defined else None,
                'defined_draws': len(defined)}

    rng = np.random.default_rng(seed)
    lengths = {j: defaultdict(list) for j in FAMILIES}
    kappas = defaultdict(list)
    critical = defaultdict(list)
    shared = []
    for sample in paper_draws(rows, rng, draws):
        for judge, stats in length_score_correlations(sample).items():
            for key in ('pooled_r', 'generator_centered_r'):
                lengths[judge][key].append(stats[key])
        agreement = consistency(sample)
        for pair, stats in agreement['agreement'].items():
            kappas[pair].append(stats['all_checks']['linear_kappa'])
        for key in ('both_fraction', 'either_fraction'):
            critical[key].append(agreement['critical'][key])
        # Both generator groups contain the same sampled papers and prompts.
        means = [mean(r['cross']['gemini']['index'] for r in sample if r['generator'] == g)
                 for g in ('claude', 'codex')]
        shared.append(means[0] - means[1])

    audit = {}
    for family in FAMILIES:
        subset = [r for r in rows if r['generator'] == family and r['own'] is not None]
        differences = [mean(r['own']['index'] - r['index'] for r in sample)
                       for sample in paper_draws(subset, rng, draws)]
        audit[family] = {'n_plans': len(subset), 'n_papers': len({r['paper_id'] for r in subset}),
                         **interval(differences)}
    return {'unit': 'paper within field', 'resamples': draws, 'seed': seed,
            'own_minus_outside': audit,
            'length': {j: {k: interval(v) for k, v in stats.items()} for j, stats in lengths.items()},
            'linear_kappa': {pair: interval(v) for pair, v in kappas.items()},
            'critical': {key: interval(v) for key, v in critical.items()},
            'shared_judge_claude_minus_codex': interval(shared)}


def paired_sign_flip(paper_effects):
    """Exact two-sided sign-flip test on the twelve paired paper contrasts."""
    effects = [r['difference'] for r in paper_effects]
    observed = abs(sum(effects))
    extreme = sum(abs(sum(d * s for d, s in zip(effects, signs))) >= observed - 1e-10
                  for signs in product((-1, 1), repeat=len(effects)))
    return {'n_papers': len(effects), 'assignments': 2 ** len(effects),
            'two_sided_p': extreme / 2 ** len(effects)}


def control_pairs(queue, answers, specs, summary):
    """Join matched variants by their hidden key, never by presentation position."""
    pairs = {s['id']: {'pair_id': s['id'], 'target': s['target_rule'], 'field': s['field'],
                       'judges': {f: {} for f in FAMILIES}} for s in specs if s['split'] == 'test'}
    by_id = {s['id']: s for s in specs}
    for req in queue:
        if req['kind'] != 'control' or req['split'] != 'test':
            continue
        spec = by_id[req['control_id']]
        target = spec['target_rule']
        variant = spec['variants'][req['variant']]
        payload = control_text(spec, variant)
        answer = answers[req['id']]
        aligned = evidence_alignment(answer, payload['fragment'])
        check = answer['checks'][target]
        key = {'budget': 'labels_used', 'measurement': 'reported_unit',
               'separation': 'selection_partition'}[target]
        fact = str(variant[key])
        pairs[spec['id']]['judges'][req['family']][req['variant']] = {
            'request_id': req['id'], 'label': check['label'], 'quote': check['quote'],
            'literal_quote': aligned[target], 'target_fact': fact,
            'literal_quote_contains_fact': aligned[target] and bool(re.search(
                rf'(?<!\w){re.escape(fact)}(?!\w)', check['quote'])),
            'all_labels': {k: v['label'] for k, v in answer['checks'].items()}}
    results = {}
    for judge in FAMILIES:
        mates = [p['judges'][judge] for p in pairs.values()]
        cells = [cell for m in mates for cell in m.values()]
        stats = summary[judge]
        results[judge] = {k: v for k, v in stats.items() if k != 'paired_rows'}
        results[judge].update(
            mean_damaged_minus_compliant=mean(m['damaged']['label'] - m['compliant']['label'] for m in mates),
            literal_target_quotes=sum(c['literal_quote'] for c in cells),
            quotes_containing_target_fact=sum(c['literal_quote_contains_fact'] for c in cells),
            n_quotes=len(cells))
    return list(pairs.values()), results


def visible_tokens(family, usage):
    """Provider-specific estimate; leave a missing breakdown undefined."""
    if family == 'gemini':
        return usage.get('candidatesTokenCount')
    thinking = (usage.get('output_tokens_details') or {}).get('thinking_tokens') if family == 'claude' else usage.get('reasoning_output_tokens')
    total = usage.get('output_tokens')
    if thinking is None or total is None:
        return None
    return total - thinking


def score_designs(root, papers, queue, answers, completed):
    """Keep manifest order, followed by fixed family and plain/checklist order."""
    ratings = {}
    for req in queue:
        if req['kind'] == 'rating' and req['split'] == 'test':
            ratings.setdefault(req['depends_on'][0], []).append(req)
    designs = []
    for paper in papers:
        if paper['split'] != 'test':
            continue
        reference = read_json(root / paper['reference_path'])
        for family in FAMILIES:
            for condition in CONDITIONS:
                gid = f'g-{paper["id"]}-{family}-{condition}'
                text = answers[gid]['text']
                visible = visible_tokens(family, completed[gid].get('usage') or {})
                row = {'paper_id': paper['id'], 'field': paper['field'], 'generator': family,
                       'condition': condition, 'generation_id': gid, 'reference': paper['reference_path'],
                       'characters': len(text), 'words': len(text.split()), 'visible_tokens_estimate': visible,
                       'cross': {}, 'own': None}
                for req in ratings[gid]:
                    answer = answers[req['id']]
                    score = {'request_id': req['id'], 'index': audit_index(answer),
                             'labels': {k: answer['checks'][k]['label'] for k in CHECKS},
                             'critical': answer['critical_error']}
                    if req.get('own_family'):
                        row['own'] = score
                        continue
                    score['resources'] = {}
                    for k in RESOURCES:
                        names = answer['resources'][k]
                        result = concordance(names, reference[k])
                        if not reference[k]:
                            result['precision'] = None
                        score['resources'][k] = {**result, 'extracted': names,
                                                 'reference_size': len(reference[k])}
                    row['cross'][req['family']] = score
                if set(row['cross']) != set(FAMILIES) - {family}:
                    raise Blocked(f'Incomplete cross-family pair for {gid}')
                row['index'] = mean(s['index'] for s in row['cross'].values())
                designs.append(row)
    return designs


def family_sensitivity(rows):
    by_judge, by_generator, common = {}, {}, []
    for family in FAMILIES:
        rated = [r for r in rows if family in r['cross']]
        by_judge[family] = {
            'n_designs': len(rated),
            'index': condition_means(rated, lambda r: r['cross'][family]['index']),
            'checks': {k: condition_means(rated, lambda r: r['cross'][family]['labels'][k])
                       for k in CHECKS}}
        generated = [r for r in rows if r['generator'] == family]
        by_generator[family] = condition_means(generated, lambda r: r['index'])
        left, right = (f for f in FAMILIES if f != family)
        # Both generators contribute the same papers and both conditions to this judge.
        for condition in (*CONDITIONS, 'both'):
            values = {g: [r['cross'][family]['index'] for r in rated if r['generator'] == g
                          and condition in ('both', r['condition'])] for g in (left, right)}
            common.append({'judge': family, 'condition': condition, 'left': left, 'right': right,
                           'per_generator': len(values[left]), 'left_mean': mean(values[left]),
                           'right_mean': mean(values[right]),
                           'left_minus_right': mean(values[left]) - mean(values[right])})
    return {'by_judge': by_judge, 'by_generator': by_generator, 'common_judge': common}


def consistency(rows):
    agreements, proportions = {}, {}
    for left, right in combinations(FAMILIES, 2):
        subset = [r for r in rows if left in r['cross'] and right in r['cross']]
        paired = {k: [(r['cross'][left]['labels'][k], r['cross'][right]['labels'][k])
                      for r in subset] for k in CHECKS}
        agreements[f'{left}/{right}'] = {
            'by_check': {k: ordinal_agreement(p) for k, p in paired.items()},
            'all_checks': ordinal_agreement([p for group in paired.values() for p in group])}
    for k in CHECKS:
        proportions[k] = {}
        for condition in CONDITIONS:
            counts = Counter(s['labels'][k] for r in rows if r['condition'] == condition
                             for s in r['cross'].values())
            proportions[k][condition] = {'counts_0_1_2': [counts[i] for i in range(3)],
                                         'proportions_0_1_2': [counts[i]/counts.total() for i in range(3)],
                                         'mean_label': sum(i * n for i, n in counts.items()) / counts.total()}
    counts = Counter(sum(s['critical'] for s in r['cross'].values()) for r in rows)
    return {'agreement': agreements, 'check_labels': proportions,
            'critical': {'both': counts[2], 'either': counts[1] + counts[2], 'one_only': counts[1],
                         'neither': counts[0], 'n_designs': len(rows),
                         'both_fraction': counts[2]/len(rows),
                         'either_fraction': (counts[1] + counts[2])/len(rows)}}


def own_audit(rows):
    comparisons = []
    for r in rows:
        if r['own'] is None:
            continue
        cross_critical = mean(s['critical'] for s in r['cross'].values())
        comparisons.append({'generation_id': r['generation_id'], 'judge': r['generator'],
                            'condition': r['condition'], 'own_request': r['own']['request_id'],
                            'own_index': r['own']['index'], 'cross_index': r['index'],
                            'index_delta': r['own']['index'] - r['index'],
                            'own_critical': r['own']['critical'], 'cross_critical_mean': cross_critical,
                            'critical_delta': int(r['own']['critical']) - cross_critical})
    groups = {}
    for group in (*FAMILIES, 'all'):
        subset = [s for s in comparisons if group in ('all', s['judge'])]
        groups[group] = {'n': len(subset), 'mean_index_delta': mean(s['index_delta'] for s in subset),
                         'mean_critical_delta': mean(s['critical_delta'] for s in subset),
                         'index_delta_by_condition': condition_means(subset, lambda s: s['index_delta'])}
    return {'designs': comparisons, 'groups': groups}


def resource_summary(rows):
    by_judge, disagreement = {}, {}
    for judge in FAMILIES:
        by_judge[judge] = {}
        for k in RESOURCES:
            metrics = [r['cross'][judge]['resources'][k] for r in rows if judge in r['cross']]
            group = {'n_extractions': len(metrics)}
            for stat in ('precision', 'recall'):
                defined = [m[stat] for m in metrics if m[stat] is not None]
                group[stat] = {'defined': len(defined), 'macro_mean': mean(defined) if defined else None}
            by_judge[judge][k] = group
    for k in RESOURCES:
        names_differ = matches_differ = 0
        for r in rows:
            a, b = [s['resources'][k] for s in r['cross'].values()]
            names = [{' '.join(n.casefold().split()) for n in m['extracted']} for m in (a, b)]
            names_differ += names[0] != names[1]
            matches_differ += a['matched'] != b['matched']
        disagreement[k] = {'n_designs': len(rows), 'extracted_sets_differ': names_differ,
                           'matched_reference_sets_differ': matches_differ}
    return {'by_judge': by_judge, 'extraction_disagreement': disagreement}


def first_cases(rows, answers):
    cases = {}
    for row in rows:
        scores = sorted(row['cross'].items())
        for k in (*CHECKS, 'critical'):
            if k in cases:
                continue
            evidence = {}
            for judge, score in scores:
                answer = answers[score['request_id']]
                if k == 'critical':
                    item = {'label': answer['critical_error'], 'reason': answer['critical_reason']}
                else:
                    item = dict(answer['checks'][k])
                    text = answers[row['generation_id']]['text']
                    item['literal_quote'] = bool(item['quote']) and item['quote'] in text
                evidence[judge] = {**item, 'request_id': score['request_id']}
            if len({e['label'] for e in evidence.values()}) > 1:
                cases[k] = {'generation_id': row['generation_id'], 'judges': evidence}
    return cases


def coverage(ledger, records, queue, answers):
    outcomes = []
    for record in records:
        folder = record.get('attempt_folder', record['request_id'])
        row = {'folder': folder, 'request_id': record['request_id'], 'kind': record['kind'],
               'split': record['split'], 'status': record['status'],
               'finish_reason': record.get('finish_reason'), 'http_status': None}
        if record['status'] != 'complete' and (ledger.root / folder / 'http.json').exists():
            row['http_status'] = read_json(ledger.root / folder / 'http.json')['status']
        outcomes.append(row)
    groups = {}
    for split in ('pilot', 'test', 'all'):
        cells = [r for r in queue if split in ('all', r['split'])]
        attempts = [r for r in outcomes if split in ('all', r['split'])]
        usable = sum(r['id'] in answers for r in cells)
        # Only explicit transport dispositions qualify as recorded refusals.
        refusals = sum(str(r['finish_reason']).casefold() in ('refusal', 'safety', 'content_filter')
                       for r in attempts)
        groups[split] = {'attempts': len(attempts), 'cells': len(cells), 'usable_cells': usable,
                         'usable_attempt_fraction': sum(r['status']=='complete' for r in attempts)/len(attempts),
                         'missing_cell_fraction': 1 - usable/len(cells),
                         'explicit_refusal_attempts': refusals, 'refusal_attempt_fraction': refusals/len(attempts)}
    return {'groups': groups, 'attempts': outcomes}


def pessimistic_effect(queue, answers, scores):
    """Zero only a missing design. An available design lacking a score stays undefined."""
    differences = {}
    penalized = []
    for req in queue:
        if req['kind'] != 'generation' or req['split'] != 'test':
            continue
        gid = req['id']
        if gid not in answers:
            value = 0
            penalized.append(gid)
        else:
            value = scores.get(gid)
            if value is None:
                return {'status': 'unscored available design', 'mean': None}
        differences.setdefault(req['paper_id'], {}).setdefault(req['family'], {})[req['condition']] = value
    paper = {pid: mean(c['checklist'] - c['plain'] for c in systems.values())
             for pid, systems in differences.items()}
    return {'status': 'complete', 'penalized_designs': penalized, 'paper_differences': paper,
            'mean': mean(paper.values())}


def write_heldout(root, ledger, papers, controls, queue, answers, records, summary):
    from .common import save_json
    from .figures import checklist_figure, control_figure

    out = root / 'results/processed'
    figs = root / 'figures'
    figs.mkdir(exist_ok=True)
    completed = {r['request_id']: r for r in records if r['status'] == 'complete'}
    rows = score_designs(root, papers, queue, answers, completed)
    pairs, targets = control_pairs(queue, answers, controls, summary['main']['controls'])
    for row in rows:
        cells = [row, *row['cross'].values()]
        if row['own'] is not None:
            cells.append(row['own'])
        for cell in cells:
            rid = cell.get('request_id', row['generation_id'])
            record = completed[rid]
            cell['source'] = str((ledger.root / record.get('attempt_folder', rid) / 'result.json').relative_to(root))
    usage = {}
    for f in FAMILIES:
        selected = [r for r in rows if r['generator'] == f]
        usage[f] = {}
        for c in CONDITIONS:
            group = [r for r in selected if r['condition'] == c]
            tokens = [r['visible_tokens_estimate'] for r in group if r['visible_tokens_estimate'] is not None]
            usage[f][c] = {'n': len(group), 'mean_words': mean(r['words'] for r in group),
                           'mean_characters': mean(r['characters'] for r in group),
                           'mean_visible_tokens_estimate': mean(tokens) if tokens else None,
                           'known_token_counts': len(tokens), 'above_1200_estimated_tokens': sum(n>1200 for n in tokens)}
    model_ids = {f: sorted({r['model'] for r in completed.values() if r['family'] == f}) for f in FAMILIES}
    corpus = {f: dict(Counter(p['split'] for p in papers if p['field'] == f)) for f in ('nlp', 'forecasting')}
    table = ['# Corpus and system access', '', '| Field | Pilot papers | Held-out papers |',
             '|---|---:|---:|']
    for field, counts in corpus.items():
        table.append(f"| {field.upper() if field == 'nlp' else field.title()} | {counts['pilot']} | {counts['test']} |")
    table += ['', '| System observed | Access during collection | Held-out designs |',
              '|---|---|---:|']
    for f, ids in model_ids.items():
        access = 'Free Developer API' if f == 'gemini' else 'Native subscription'
        table.append(f"| {', '.join(ids)} | {access} | {sum(r['generator']==f for r in rows)} |")
    (figs / 'corpus-access.md').write_text('\n'.join(table) + '\n')
    analysis = {'controls': targets, 'primary_index': condition_means(rows, lambda r: r['index']),
                'paper_effects': summary['paper_effects'], 'bootstrap': summary['bootstrap'],
                'pessimistic': pessimistic_effect(queue, answers, {r['generation_id']: r['index'] for r in rows}),
                'sensitivity_intervals': sensitivity_intervals(rows),
                'paired_sign_flip': paired_sign_flip(summary['paper_effects']),
                'sensitivity': family_sensitivity(rows), 'consistency': consistency(rows),
                'own_family': own_audit(rows), 'resources': resource_summary(rows), 'lengths': usage,
                'posthoc_length_score': length_score_correlations(rows),
                'coverage': coverage(ledger, records, queue, answers), 'corpus': corpus, 'models': model_ids}
    save_json(out / 'designs.json', rows)
    save_json(out / 'control-pairs.json', pairs)
    save_json(out / 'disagreement-cases.json', first_cases(rows, answers))
    save_json(out / 'heldout.json', analysis)
    control_figure(figs / 'control-decisions.png', pairs, targets)
    checklist_figure(figs / 'paper-effects.png', analysis['paper_effects'], analysis['bootstrap'])
    return 'results/processed/heldout.json'
