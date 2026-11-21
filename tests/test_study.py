import copy
import json
from pathlib import Path
import pytest
from design_eval.common import Blocked, digest, save_json
from design_eval.study import (validate_controls, control_violation, control_text, schedule,
                               assemble, validate_answer, validate_corpus, CHECKS, FAMILIES)
from design_eval.analysis import audit_index, paper_bootstrap, paper_effects, concordance, control_summary

ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture
def controls():return json.loads((ROOT/'data/controls/specs.json').read_text())

@pytest.fixture
def papers():
    return [{'id':f'{field}-{i:02}', 'field':field,'split':'pilot' if i==0 else 'test',
             'packet_path':f'data/packets/{field}-{i:02}.json'}
            for field in ('nlp','forecasting') for i in range(7)]


def rating(label=2):
    return {'checks':{k:{'label':label,'quote':'observed span','anchor':'task','reason':'reason'} for k in CHECKS},
            'critical_error':False,'critical_reason':'','resources':{'datasets':[],'baselines':[],'metrics':[]}}


def test_controls_correspond_to_single_text_edit(controls):
    validate_controls(controls)
    for c in controls:
        assert not control_violation(c,c['variants']['compliant'])
        assert control_violation(c,c['variants']['damaged'])
        a=control_text(c,c['variants']['compliant']);b=control_text(c,c['variants']['damaged'])
        assert a['scenario']==b['scenario'] and a['fragment']!=b['fragment']
    controls[0]['variants']['damaged']['labels_used']=100000
    with pytest.raises(Blocked):validate_controls(controls)


def test_accounting_and_balanced_own_family(papers,controls):
    from collections import Counter
    q=schedule(papers,controls)
    assert q==schedule(papers,controls)
    assert len({r['id'] for r in q})==360
    assert Counter(r['family'] for r in q)==dict.fromkeys(FAMILIES,120)
    assert Counter(r['family'] for r in q if r['split']=='pilot')==dict.fromkeys(FAMILIES,20)
    assert Counter(r['kind'] for r in q)=={'generation':84,'rating':180,'control':96}
    own=[r for r in q if r.get('own_family')]
    assert len({r['paper_id'] for r in own})==12
    assert Counter(r['family'] for r in own)==dict.fromkeys(FAMILIES,4)
    for f in FAMILIES:
        assert sum(r['depends_on'][0].endswith('-plain') for r in own if r['family']==f)==2
    pilot_pairs={r['control_id'] for r in q if r['kind']=='control' and r['split']=='pilot'}
    test_pairs={r['control_id'] for r in q if r['kind']=='control' and r['split']=='test'}
    assert not pilot_pairs & test_pairs


def test_generator_reads_packet_only(tmp_path,papers,controls):
    import shutil
    shutil.copytree(ROOT/'prompts',tmp_path/'prompts')
    p=papers[0];save_json(tmp_path/p['packet_path'],{'objective':'Evaluate a method','method':'Some algorithm','constraints':[]})
    # Deliberately invalid reference paths cannot be read by assembly.
    p['reference_path']='does-not-exist'
    req=next(r for r in schedule(papers,controls) if r['kind']=='generation' and r['paper_id']==p['id'])
    prompt=assemble(tmp_path,req,papers,controls,{})
    assert 'Some algorithm' in prompt and 'does-not-exist' not in prompt and p['id'] not in prompt
    save_json(tmp_path/p['packet_path'],{'method':'Some algorithm','reference':'leaked'})
    with pytest.raises(Blocked):assemble(tmp_path,req,papers,controls,{})


def test_control_prompts_hide_keys(tmp_path,papers,controls):
    import shutil
    shutil.copytree(ROOT/'prompts',tmp_path/'prompts')
    req=next(r for r in schedule(papers,controls) if r['kind']=='control')
    prompt=assemble(tmp_path,req,papers,controls,{})
    assert req['id'] not in prompt and 'target_rule' not in prompt and 'damaged' not in prompt and 'compliant' not in prompt


@pytest.mark.parametrize('value',[3,-1,True,'2',None])
def test_labels_cannot_be_coerced(value):
    r=rating();r['checks'][CHECKS[0]]['label']=value
    with pytest.raises(Blocked):validate_answer('rating',json.dumps(r))


def test_malformed_and_refusal_preserved_by_rejection():
    with pytest.raises(Blocked):validate_answer('rating','I cannot assess this')
    assert audit_index(validate_answer('rating',json.dumps(rating(1))))==50
    assert audit_index(rating(2))==100


def test_paired_effect_uses_paper_and_excludes_own_family(papers,controls):
    q=schedule(papers,controls)
    answers={r['id']:rating(0 if r.get('own_family') or r['depends_on'][0].endswith('-plain') else 2)
             for r in q if r['kind']=='rating' and r['split']=='test'}
    effects=paper_effects(q,answers,papers)
    assert len(effects)==12 and all(x['difference']==100 for x in effects)
    boot=paper_bootstrap(effects)
    assert boot['mean']==100 and boot['interval']==[100,100]
    assert boot==paper_bootstrap(effects)
    with pytest.raises(Blocked):paper_bootstrap(effects+[effects[0]])
    del answers[next(k for k in answers if k.startswith('r-'))]
    assert any(x['difference'] is None for x in paper_effects(q,answers,papers))


def test_control_failures_and_missing_are_not_passes(papers,controls):
    q=schedule(papers,controls)
    s=control_summary(q,{},controls,'pilot')
    assert all(not v['passes'] and not v['complete'] and v['missing']==8 for v in s.values())
    answers={}
    by_id={c['id']:c for c in controls}
    for r in q:
        if r['kind']=='control' and r['split']=='pilot':
            spec=by_id[r['control_id']]
            answers[r['id']]={'checks':{key:{'label':0 if key==spec['target_rule'] and r['variant']=='damaged' else 2} for key in ('separation','measurement','budget')}}
    assert all(v['passes'] for v in control_summary(q,answers,controls,'pilot').values())


def test_pilot_gate_accounts_for_missing_rating_without_imputing_it(papers,controls):
    from design_eval.analysis import pilot_summary
    q = schedule(papers,controls)
    pilot = [r for r in q if r['split']=='pilot']
    specs = {c['id']:c for c in controls}
    answers = {r['id']:{'text':'fixture'} for r in pilot}
    for r in pilot:
        if r['kind']=='control':
            target = specs[r['control_id']]['target_rule']
            answers[r['id']] = {'checks':{k:{'label':0 if k==target and r['variant']=='damaged' else 2}
                                          for k in ('separation','measurement','budget')}}
    missing = next(r['id'] for r in pilot if r['kind']=='rating')
    del answers[missing]
    records = [dict(r,request_id=r['id'],status='complete') for r in pilot if r['id'] in answers]
    report = pilot_summary(q,answers,controls,records,{missing:{}})
    assert report['gate_ready'] and report['usable_cells']==59 and report['expected_cells']==60
    assert report['missing_cells']==[missing] and report['passing_judges']==3
    lost = [r['id'] for r in pilot if r['kind']=='control' and r['family']!='claude']
    for key in lost: del answers[key]
    records = [r for r in records if r['request_id'] not in lost]
    report = pilot_summary(q,answers,controls,records,{missing:{}})
    assert not report['gate_ready'] and report['calibration_status']=='incomplete'
    records.extend(dict(next(r for r in pilot if r['id']==key),request_id=key,status='unusable') for key in lost)
    report = pilot_summary(q,answers,controls,records,{missing:{}})
    assert report['calibration_status']=='failed' and report['passing_judges']==1


def test_alias_matching_does_not_invent_resources():
    r=concordance(['F1 score','Unknown metric'],{'F1':['f1 score']})
    assert r['precision']==.5 and r['recall']==1 and r['unmatched_unverified']==['unknown metric']
    assert concordance([], {})['recall'] is None


def test_evidence_alignment_is_literal_not_semantic():
    from design_eval.study import evidence_alignment
    r=rating();r['checks'][CHECKS[0]]['quote']='invented quote'
    aligned=evidence_alignment(r,'An observed span in the design.')
    assert aligned[CHECKS[0]] is False and aligned[CHECKS[1]] is True


def test_null_critical_reason_only_for_explicit_negative_decision():
    value = rating()
    value['critical_reason'] = None
    accepted = validate_answer('rating', json.dumps(value))
    assert accepted == value
    assert audit_index(accepted) == audit_index(rating())
    for decision in (True, None, 0, 'false'):
        value['critical_error'] = decision
        with pytest.raises(Blocked):
            validate_answer('rating', json.dumps(value))
    value['critical_error'] = False
    del value['critical_reason']
    with pytest.raises(Blocked):
        validate_answer('rating', json.dumps(value))
    value['critical_reason'] = 0
    with pytest.raises(Blocked):
        validate_answer('rating', json.dumps(value))
