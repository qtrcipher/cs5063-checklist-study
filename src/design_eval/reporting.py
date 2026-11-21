"""Aggregate a saved set of observations with the same procedure for both data layouts."""
from .analysis import control_summary, main_summary, paper_bootstrap, paper_effects, pilot_summary
from .common import save_json


def write_report(root, ledger, papers, controls, queue, answers, records, unavailable,
                 revision, revision_counts=None):
    effects=paper_effects(queue,answers,papers)
    result={'status':'complete' if len(answers)==360 else 'incomplete; no study conclusions',
            'completed_requests':len(answers),'expected_requests':360,
            'study_revision':revision,
            'active_results_root':str(ledger.root.relative_to(root.resolve())),
            'unusable_requests':[r['request_id'] for r in records if r['status']=='unusable'],
            'unavailable_requests':list(unavailable),
            'pilot':pilot_summary(queue,answers,controls,records,unavailable),
            'main':main_summary(queue,answers,controls,records),
            'attempts':len(records),'pilot_controls':control_summary(queue,answers,controls,'pilot'),
            'test_controls':control_summary(queue,answers,controls,'test'),
            'paper_effects':effects,'bootstrap':paper_bootstrap(effects) if effects else {'status':'no data'},
            'interpretation':'AI labels are not human ratings; synthetic accuracy is not overall design quality.'}
    if revision_counts is not None:
        reused, excluded = revision_counts
        result.update(reused_native_cells=reused, new_revision_attempts=len(records)-reused,
                      excluded_historical_attempts=excluded)
    if set(answers) == {r['id'] for r in queue}:
        from .heldout import write_heldout
        result['heldout_analysis'] = write_heldout(root.resolve(), ledger, papers, controls,
                                                  queue, answers, records, result)
    save_json(root/'results/processed/summary.json',result)
    return result
