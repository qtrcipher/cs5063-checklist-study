"""Rebuild the study outputs from the portable, text-only release."""
from pathlib import Path
from types import SimpleNamespace

from .common import Blocked, digest, inside, read_json
from .reporting import write_report
from .study import assemble, schedule, validate_answer, validate_controls, validate_corpus


def replay(root):
    root = root.resolve()
    inputs = read_json(root / 'configs/replay.json')
    for name, checksum in inputs['input_hashes'].items():
        if digest(inside(root, name).read_bytes()) != checksum:
            raise Blocked(f'Input checksum mismatch: {name}')
    papers = validate_corpus(root, read_json(root / 'data/manifest.json'))
    controls = read_json(root / 'data/controls/specs.json')
    validate_controls(controls)
    queue = schedule(papers, controls, inputs['seed'])
    if queue != read_json(root / 'configs/request-schedule.json'):
        raise Blocked('Schedule mismatch')
    raw = root / 'results/replacement-raw'
    records = read_json(raw / 'attempts.json')
    requests = {r['id']: r for r in queue}
    answers = {}
    for record in records:
        req = requests[record['request_id']]
        if any(req[k] != record[k] for k in ('kind', 'split', 'family')):
            raise Blocked('Attempt does not match its scheduled cell')
        if record['status'] == 'complete':
            if req['id'] in answers:
                raise Blocked('Duplicate completed cell')
            folder = inside(raw, record.get('attempt_folder', req['id']))
            text = read_json(folder / 'result.json')['text']
            answers[req['id']] = validate_answer(req['kind'], text)
    if set(answers) != set(requests):
        raise Blocked('Incomplete saved-answer set')
    designs = {rid: answer['text'] for rid, answer in answers.items()
               if requests[rid]['kind'] == 'generation'}
    for record in records:
        req = requests[record['request_id']]
        prompt = assemble(root, req, papers, controls, designs)
        if digest(prompt.encode()) != record['prompt_sha256']:
            raise Blocked(f"Prompt mismatch for {req['id']}")
    return write_report(root, SimpleNamespace(root=raw), papers, controls, queue,
                        answers, records, {}, inputs['revision'],
                        (inputs['reused_native_cells'], inputs['excluded_historical_attempts']))


if __name__ == '__main__':
    summary = replay(Path.cwd())
    print(f"{summary['completed_requests']} answers, {summary['attempts']} attempts.")
    print("Results are in results/processed/ and figures/.")
