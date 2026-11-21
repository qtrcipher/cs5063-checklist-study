"""Offline descriptive statistics. Synthetic accuracy is not scientific validity."""
from collections import Counter
import numpy as np
from scipy.stats import beta
from .common import Blocked
from .study import CHECKS, FAMILIES, control_violation


def audit_index(rating):
    labels = [rating['checks'][k]['label'] for k in CHECKS]
    if any(type(x) is not int or x not in (0, 1, 2) for x in labels):
        raise Blocked('Invalid label in aggregation')
    return 10.0 * sum(labels)


def binomial_interval(successes, count, alpha=.05):
    if count == 0:
        return None
    return [0.0 if successes == 0 else float(beta.ppf(alpha/2, successes, count-successes+1)),
            1.0 if successes == count else float(beta.ppf(1-alpha/2, successes+1, count-successes))]


def control_summary(schedule, answers, controls, split):
    specs = {c['id']: c for c in controls if c['split'] == split}
    by_family = {}
    for family in FAMILIES:
        rows=[]
        for req in schedule:
            if req['kind'] != 'control' or req['split'] != split or req['family'] != family:
                continue
            spec=specs[req['control_id']]
            answer=answers.get(req['id'])
            label=None if answer is None else answer['checks'][spec['target_rule']]['label']
            rows.append({'request_id':req['id'], 'pair_id':spec['id'], 'variant':req['variant'],
                         'expected_violation':control_violation(spec,spec['variants'][req['variant']]),
                         'label':label, 'flagged':None if label is None else label == 0})
        damaged=[r for r in rows if r['expected_violation']]
        compliant=[r for r in rows if not r['expected_violation']]
        detections=sum(r['flagged'] is True for r in damaged)
        false_alarms=sum(r['flagged'] is True for r in compliant)
        missing=sum(r['label'] is None for r in rows)
        required=4 if split=='pilot' else 12
        complete=len(damaged)==len(compliant)==required and not missing
        threshold=(3,1) if split=='pilot' else (10,2)
        by_family[family]={'detections':detections,'false_alarms':false_alarms,
                           'expected_per_variant':required,'observed_damaged':len(damaged)-sum(r['label'] is None for r in damaged),
                           'observed_compliant':len(compliant)-sum(r['label'] is None for r in compliant),
                           'missing':missing,'complete':complete,
                           'passes':complete and detections>=threshold[0] and false_alarms<=threshold[1],
                           'detection_interval':binomial_interval(detections,required) if complete else None,
                           'false_alarm_interval':binomial_interval(false_alarms,required) if complete else None,
                           'paired_rows':rows}
    return by_family


def pilot_summary(schedule, answers, controls, records, unavailable):
    """Account for every pilot cell; missing observations never become scores."""
    pilot = [r for r in schedule if r['split']=='pilot']
    expected = {r['id'] for r in pilot}
    usable = expected & answers.keys()
    missing = expected & (set(unavailable) | {r['request_id'] for r in records if r['status']=='unusable'})
    if usable & missing:
        raise Blocked('Pilot cell is both usable and missing')
    pending = expected - usable - missing
    control_ids = {r['id'] for r in pilot if r['kind']=='control'}
    calibration = control_summary(schedule,answers,controls,'pilot')
    passing = sum(r['passes'] for r in calibration.values())
    status = 'passed' if passing >= 2 else 'incomplete' if pending & control_ids else 'failed'
    return {'expected_cells':len(expected),'usable_cells':len(usable),
            'missing_cells':sorted(missing),'pending_cells':sorted(pending),
            'accounted_cells':len(usable|missing),
            'transport_attempts':sum(r['split']=='pilot' for r in records),
            'passing_judges':passing,'calibration_status':status,'controls':calibration,
            'gate_ready':not pending and passing >= 2,
            'interpretation':'Pilot-only AI calibration; missing cells retain no score; no human validity or held-out inference.'}


def main_summary(schedule, answers, controls, records):
    """Report collection coverage separately from the control-quality threshold."""
    requests = [r for r in schedule if r['split']=='test']
    expected = {r['id'] for r in requests}
    usable = expected & answers.keys()
    missing = expected & {r['request_id'] for r in records if r['status']=='unusable'}
    if usable & missing:
        raise Blocked('Main cell is both usable and missing')
    pending = expected - usable - missing
    calibration = control_summary(schedule, answers, controls, 'test')
    return {'expected_cells':len(expected),'usable_cells':len(usable),
            'missing_cells':sorted(missing),'pending_cells':sorted(pending),
            'accounted_cells':len(usable|missing),
            'transport_attempts':sum(r['split']=='test' for r in records),
            'by_kind':{kind:{'expected':sum(r['kind']==kind for r in requests),
                            'usable':sum(r['kind']==kind and r['id'] in usable for r in requests)}
                       for kind in ('generation','rating','control')},
            'controls':calibration,'passing_judges':sum(r['passes'] for r in calibration.values()),
            'thresholds':{'detections_at_least':10,'false_alarms_at_most':2,'per_variant':12},
            'controls_evaluated':all(r['complete'] for r in calibration.values()),
            'collection_complete':not pending,
            'gate_ready':not pending and all(r['complete'] for r in calibration.values()),
            'interpretation':'Incomplete controls establish no pass; poor controls restrict later claims, not data retention.'}


def paper_effects(schedule, answers, papers):
    generations={r['id']:r for r in schedule if r['kind']=='generation' and r['split']=='test'}
    ratings={}
    for req in schedule:
        if req['kind']!='rating' or req['split']!='test' or req.get('own_family') or req['id'] not in answers:
            continue
        parent=req['depends_on'][0]
        if parent not in generations or req['family']==generations[parent]['family']:
            raise Blocked('Own-family score in primary pool')
        ratings.setdefault(parent, {})[req['family']]=audit_index(answers[req['id']])
    rows=[]
    for paper in sorted((p for p in papers if p['split']=='test'), key=lambda p:p['id']):
        differences=[]
        for family in FAMILIES:
            ids=[f'g-{paper["id"]}-{family}-{c}' for c in ('plain','checklist')]
            wanted=set(FAMILIES)-{family}
            if any(set(ratings.get(i,{}))!=wanted for i in ids):
                differences=[];break
            scores=[np.mean(list(ratings[i].values())) for i in ids]
            differences.append(float(scores[1]-scores[0]))
        rows.append({'paper_id':paper['id'],'field':paper['field'],
                     'difference':float(np.mean(differences)) if len(differences)==3 else None})
    return rows


def paper_bootstrap(rows, n=2000, seed=5063):
    if len({r['paper_id'] for r in rows})!=len(rows):
        raise Blocked('Bootstrap rows must be independent papers')
    if any(r['difference'] is None for r in rows):
        return {'status':'incomplete','interval':None}
    if Counter(r['field'] for r in rows)!={'nlp':6,'forecasting':6}:
        raise Blocked('Bootstrap requires six held-out papers in each field')
    strata=[np.array([r['difference'] for r in rows if r['field']==f]) for f in ('nlp','forecasting')]
    rng=np.random.default_rng(seed)
    draws=np.array([np.concatenate([rng.choice(a,len(a),replace=True) for a in strata]).mean() for _ in range(n)])
    return {'status':'complete','mean':float(np.mean([r['difference'] for r in rows])),
            'interval':[float(x) for x in np.quantile(draws,[.025,.975])],
            'resamples':n,'seed':seed,'unit':'paper, stratified by field'}


def concordance(names, aliases):
    """Exact case/whitespace-normalized aliases only; no semantic forced matches."""
    normal=lambda s:' '.join(s.casefold().split())
    proposed={normal(n) for n in names}
    canonical={k:{normal(k),*(normal(a) for a in v)} for k,v in aliases.items()}
    matched={k for k,v in canonical.items() if v & proposed}
    matched_names={n for n in proposed if any(n in v for v in canonical.values())}
    return {'precision':len(matched_names)/len(proposed) if proposed else None,
            'recall':len(matched)/len(canonical) if canonical else None,
            'matched':sorted(matched),'unmatched_unverified':sorted(proposed-matched_names)}
