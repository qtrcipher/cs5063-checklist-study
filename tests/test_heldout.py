from itertools import product

import pytest

from design_eval.heldout import (family_sensitivity, first_cases, ordinal_agreement,
                                 pessimistic_effect, resource_summary, visible_tokens)
from design_eval.study import CHECKS, FAMILIES


def test_weighted_kappa_preserves_distance_and_constant_margins():
    paired = [(0, 0), (1, 2), (2, 0)]
    stats = ordinal_agreement(paired)
    assert stats['exact'] == 1
    assert stats['linear_kappa'] == pytest.approx(1 - 9/9)
    assert ordinal_agreement([(1, 1)] * 4) == {
        'n': 4, 'exact': 4, 'exact_fraction': 1, 'linear_kappa': None,
        'matrix_0_1_2': [[0, 0, 0], [0, 4, 0], [0, 0, 0]]}


def test_common_judge_contrast_holds_judge_fixed():
    rows = []
    for idx, gen in enumerate(FAMILIES):
        for c in ('plain', 'checklist'):
            scores = {j: {'index': 5 * idx + 10 * k + int(c == 'checklist'),
                          'labels': dict.fromkeys(CHECKS, int(c == 'checklist'))}
                      for k, j in enumerate(FAMILIES) if j != gen}
            rows.append({'generator': gen, 'condition': c, 'cross': scores,
                         'index': sum(s['index'] for s in scores.values()) / 2})
    out = family_sensitivity(rows)
    common = next(r for r in out['common_judge'] if r['judge'] == 'codex' and r['condition'] == 'both')
    assert common['left_mean'] == 10.5 and common['right_mean'] == 20.5
    assert common['left_minus_right'] == -10 and common['per_generator'] == 2
    assert out['by_judge']['codex']['index']['checklist_minus_plain'] == 1


def test_zero_penalty_only_for_an_unusable_generation():
    queue = [{'kind': 'generation', 'split': 'test', 'paper_id': 'p', 'family': f,
              'id': f'{f}-{c}', 'condition': c} for f, c in product(FAMILIES, ('plain', 'checklist'))]
    scores = {r['id']: 60 for r in queue}
    del scores['codex-checklist']
    answer_ids = set(scores)
    out = pessimistic_effect(queue, answer_ids, scores)
    assert out['mean'] == -20 and out['penalized_designs'] == ['codex-checklist']
    assert pessimistic_effect(queue, answer_ids | {'codex-checklist'}, scores)['mean'] is None


def test_exact_extraction_disagreement_and_undefined_precision():
    def score(names):
        entry = {'extracted': names, 'matched': [], 'precision': 0 if names else None, 'recall': 0}
        return {'resources': dict.fromkeys(('datasets', 'baselines', 'metrics'), entry)}
    rows = [{'cross': {'codex': score([]), 'claude': score(['one'])}},
            {'cross': {'gemini': score([' A ']), 'codex': score(['a'])}}]
    out = resource_summary(rows)
    assert out['by_judge']['codex']['datasets']['precision'] == {'defined': 1, 'macro_mean': 0}
    assert out['extraction_disagreement']['metrics'] == {
        'n_designs': 2, 'extracted_sets_differ': 1, 'matched_reference_sets_differ': 0}


def test_first_disagreement_uses_incoming_manifest_order():
    rows, answers = [], {}
    for gid in ('z', 'a'):
        rows.append({'generation_id': gid, 'cross': {j: {'request_id': gid+j} for j in FAMILIES[:2]}})
        answers[gid] = {'text': 'fragment'}
        for i, judge in enumerate(FAMILIES[:2]):
            answers[gid+judge] = {'checks': {k: {'label': i, 'quote': 'fragment'} for k in CHECKS},
                                  'critical_error': bool(i), 'critical_reason': 'example'}
    cases = first_cases(rows, answers)
    assert set(cases) == {*CHECKS, 'critical'}
    assert {case['generation_id'] for case in cases.values()} == {'z'}


def test_missing_usage_breakdown_is_unknown():
    assert visible_tokens('claude', {'output_tokens': 30}) is None
    assert visible_tokens('codex', {'output_tokens': 30, 'reasoning_output_tokens': 7}) == 23
    assert visible_tokens('gemini', {'candidatesTokenCount': 20, 'thoughtsTokenCount': 7}) == 20


def test_audit_contrast_uses_both_cross_scores_for_same_design():
    from design_eval.heldout import own_audit
    rows = []
    for f, c in product(FAMILIES, ('plain', 'checklist')):
        rows.append({'generation_id': f+c, 'generator': f, 'condition': c, 'index': 55,
                     'cross': {'first': {'critical': False}, 'second': {'critical': True}},
                     'own': {'request_id': 'audit-'+f+c, 'index': 70, 'critical': False}})
    result = own_audit(rows)
    assert result['groups']['all']['mean_index_delta'] == 15
    assert result['groups']['all']['mean_critical_delta'] == -.5
    assert result['groups']['all']['n'] == 6


def test_resampled_papers_keep_conditions_and_field_counts_together():
    from collections import Counter
    import numpy as np
    from design_eval.heldout import paper_draws

    rows = [{'field': field, 'paper_id': field + str(i), 'condition': cond}
            for field in ('forecasting', 'nlp') for i in range(2)
            for cond in ('plain', 'checklist')]
    for sample in paper_draws(rows, np.random.default_rng(5063), 10):
        assert Counter(r['field'] for r in sample) == {'forecasting': 4, 'nlp': 4}
        counts = Counter((r['paper_id'], r['condition']) for r in sample)
        for r in rows:
            assert counts[r['paper_id'], 'plain'] == counts[r['paper_id'], 'checklist']


def test_two_sided_sign_flip_counts_ties_at_the_observed_difference():
    from design_eval.heldout import paired_sign_flip

    result = paired_sign_flip([{'difference': x} for x in (2, 2, 0)])
    assert result == {'n_papers': 3, 'assignments': 8, 'two_sided_p': .5}
