# Can a checklist improve an experimental plan?

Code and data for a paired evaluation of experimental plans in text classification and forecasting. Twelve held-out papers yielded 72 designs and 144 other-family ratings. The mean checklist-minus-plain difference was +1.11 audit-index points (95% paper bootstrap interval −0.69 to +2.92). Each judge detected 12/12 planted errors and flagged 0/12 compliant mates. The index measures judgments of written plans. The experiments proposed in those plans were never executed.

[Study repository](https://github.com/qtrcipher/cs5063-checklist-study)

## Reproduce the paper

From a fresh extraction, verify the packaged files before replay regenerates the results. Run the commands from the directory containing this README with Python 3.12 and uv installed. The study used Python 3.12.12 on Apple Silicon. Dependency installation may require internet access. Replay and tests run offline without credentials.

```sh
shasum -a 256 -c SHA256SUMS
uv sync --frozen --no-editable
uv run --offline --frozen --no-editable python -m design_eval.replay
uv run --offline --frozen --no-editable pytest -q
```

A complete replay reports **360 answers, 364 attempts**. It verifies input checksums, reassembles the scheduled prompts, checks each prompt digest against its attempt, parses the original visible answer text and regenerates five JSON files and three figure/table files. Regenerated PNGs can have different file checksums even when every pixel matches. Fonts can also differ across platforms. Inspect the numerical JSON outputs for a platform-independent comparison.

## Find an observation

| Question | Where to look |
|---|---|
| Which papers and licences? | `data/manifest.json` identifies all fourteen sources, versions, rights and hashes. `data/PROVENANCE.md` credits each source and describes the adaptations. |
| What did each planner and judge see? | `prompts/` holds the four task templates. `configs/profiles/subject-system.txt` contains the neutral system instruction. `data/packets/` contains masked methods. `data/references/` and `data/redactions/` document published choices, anchors and omissions. |
| Which request produced a score? | In `results/processed/designs.json`, follow a design's `source` or a judge's `cross.<family>.source` to the original visible text. `configs/request-schedule.json` identifies the paper, model family, condition and dependencies. |
| Which results enter the paper? | `results/processed/heldout.json` holds paper effects, bootstrap, controls, judge sensitivity, own-family audit, agreement, resource matches, lengths and attempt coverage. `disagreement-cases.json` contains the reasons for the first observed disagreements. |
| How were controls checked? | `data/controls/specs.json` records each matched pair and its predicate. `results/processed/control-pairs.json` links each target quote to its scheduled request. `summary.json` in the same directory separates pilot and held-out cells. |
| Which code produces figures and estimates? | `src/design_eval/analysis.py` and `heldout.py` implement the estimators, `figures.py` draws the plots, and `replay.py` reads the portable dataset. The tests exercise the analysis, masking and scoring rules. |

For example, search for `g-nlp-02-gemini-checklist` in the design table. Its two other-family judges disagree on the critical flag. Their reasons can be inspected directly in the linked response files. For each paper the two ratings are averaged within design, plain is subtracted from checklist within generator, and the three generator differences are averaged before resampling papers within field.

## Models, revision and source terms

The tested configurations were Claude Opus 5.5, GPT-6.1 Sol through the Codex client and Gemini 3 Flash Preview. Each used fresh, tool-free requests and medium reasoning effort. Two used native subscriptions and Gemini used a free Developer API. The active pilot incorporates sixteen unaffected native answers from an earlier revision. All held-out observations come from the active revision. The metadata records the disjoint pilot/test splits, family, version where exposed, disposition and available token counts. There is one row per attempt, including failed submissions and linked retries. Response files contain the original visible answer text. Private transport envelopes and account identifiers are excluded.

The adapted paper material carries the individual source licences listed in [the attribution register](data/PROVENANCE.md), including applicable attribution, share-alike and noncommercial conditions. The manifest links to the source papers. Replay uses the masked methods and saved answers.
