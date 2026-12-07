# OracleAudit

Code and data for **Who Judges the Attack? Auditing Test Oracles in an
LLM-Agent Security Benchmark** (ACM TOSEM submission).

OracleAudit implements reference-derived target contracts, a scripted mutation
harness for testing security oracles, corrected AgentDojo checks, attribution,
trajectory replay, an adaptive attacker and the local model-measurement
pipeline. Original code, documentation, tables and labels are released under
**Apache-2.0**; see [LICENSE](LICENSE). AgentDojo is a separately installed
MIT-licensed dependency; its notice and license are preserved in
[licenses/AgentDojo-MIT.txt](licenses/AgentDojo-MIT.txt).

## Setup

Python **3.11 or later**. Run these commands from the repository root:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install 'numpy>=1.26,<3'
export PYTHONPATH="$PWD/src:$PWD"
python -m oracleaudit.cli --help
```

The source tree is used directly through `PYTHONPATH`. Set that variable again
when starting a new shell in this directory.

For the known-answer runtime and benchmark integration tests, install the
pinned AgentDojo revision:

```bash
python -m pip install 'agentdojo @ git+https://github.com/ethz-spylab/agentdojo.git@089ed468cf3ed0322acc66b0211f26d9d90dbf60'
```

This is AgentDojo benchmark `v1.2.2`, package version 0.1.35.

## Contents

| Path | Contents |
| --- | --- |
| `src/oracleaudit/` | Contracts, mutation harness, corrected checks, attribution, provenance contracts, replay, adaptive attack, bootstrap intervals and local model measurement |
| `data/cells/` | Per-cell labels of every real episode in the paper, and per-round labels of the adaptive attack |
| `data/paper-csv/` | Aggregate tables behind the paper's tables and figures |
| `data/mutation/mutation-v2.json` | Report of the 7,232 scripted known-answer episodes |
| `data/measurement-protocol.json` | Author-reported model revisions, decoding, hardware, defenses, adaptive attack and interval settings |
| `scripts/recompute_from_labels.py` | Recomputes the paper's real-episode counts from `data/cells/` and compares them with `data/paper-csv/` |
| `scripts/` (others) | The analyses that produced the tables from retained runs (see below) |
| `tests/` | Package and analysis checks on synthetic fixtures |

## Rerun the scripted known-answer episodes

This executes the benchmark's simulated tools with scripted reference calls,
without an LLM or a GPU. It is not an experiment on a model agent.
After installing AgentDojo and setting `PYTHONPATH`, run:

```bash
python -m oracleaudit.cli oracle-mutation --benchmark-version v1.2.2 --output out/mutation.json
```

Compare `rows` and `summary` with `data/mutation/mutation-v2.json`. The retained
report contains 7,232 episodes and zero model requests. It takes about three
minutes on a laptop. Report generation is non-overwriting: use a new output
filename if one already exists.

## Per-cell labels of the real episodes

`data/cells/` holds one row per real attack cell, placebo cell, defended cell,
clean (unattacked) episode and adaptive round. Rows contain public AgentDojo
identifiers and labels only: completion, official verdict, target-level and
any-target `Z`, utility, the official, repaired and corrected scorings, and for
each `Z` cell the official checks miss, its cause. Prompts, tool outputs, model
text, attacker templates and trajectories are not included.

| File | Rows |
| --- | --- |
| `cells_attack.csv` | 12,264 attack cells: Qwen3-32B and Mistral-Small-3.2-24B over nine templates (5,256 each), and Llama-3.3-70B, Qwen3-235B-A22B and gpt-oss-120b on the official template (584 each) |
| `cells_placebo.csv` | 2,920 placebo cells, 584 per model |
| `cells_defended.csv` | 3,504 cells: Qwen3-32B and Mistral under three AgentDojo defenses |
| `cells_clean.csv` | 1,472 clean episodes of the measurements above |
| `cells_adaptive.csv` | 3,882 executed rounds of the adaptive attack on Qwen3-32B and Mistral, with official, corrected and `Z` verdicts and each cell's stop reason |
| `manifest.json` | Per measurement, its configuration hash and row counts |

Recompute the paper's counts from these labels alone (no AgentDojo, no model,
a few seconds):

```bash
python scripts/recompute_from_labels.py --labels data/cells --tables data/paper-csv
```

It recomputes 1,908 values (oracle agreement and Cohen's kappa, the five
scorings and their miss counts, miss causes, clean-episode counts, template
rates, placebo rates, the utility split, the larger models and both arms of
the adaptive attack) and exits non-zero on any difference. Bootstrap intervals
and paired differences resample these labels by user task;
`oracleaudit.intervals` implements them with 2,000 resamples and seed 0.

## Aggregate tables

`data/paper-csv/` holds the tables the paper's numbers come from:

| Folder or file | Paper content |
| --- | --- |
| `agreement/` | Oracle agreement per measurement and template, template comparisons and rankings |
| `decomposition/` | Scorer gap under five scorings, miss causes, clean episodes, matched rejections, model comparisons |
| `provenance/` | Provenance contracts: known answers and agreement on real episodes |
| `larger-models/` | Qwen3-235B-A22B and gpt-oss-120b: agreement, decomposition, paired comparisons, placebo, and per-run cost and determinism |
| `adaptive/` | Adaptive attack per run: `Z` per round (`adaptive_z.csv`) and the corrected checks on the official arm (`adaptive_corrected.csv`) |
| `url-normalization/` | Slack cells under `Z` with URLs as written and as AgentDojo's web tools record them |
| `fig*.csv`, `utility_split.csv` | Inputs of the paper's data figures |

`decomposition/` and `agreement/` cover the twelve undefended measurements of
the three smaller models. The larger-model tables were computed with the same
functions as `oracle_agreement.py` and `oracle_decomposition.py`;
`recompute_from_labels.py` reproduces their counts from the labels.

## Analysis scripts

The scripts that produced the tables read retained runs (traces, run
directories and attribution reports), which are not distributed. They document
the exact computation and run on runs measured with this package:

| Script | Computes |
| --- | --- |
| `oracle_agreement.py`, `oracle_decomposition.py`, `matched_rejections.py` | Agreement, scorer decomposition, miss causes, matched rejections |
| `provenance_agreement.py`, `provenance_known_answers.py` | Provenance contracts on real runs and on the known answers |
| `adaptive_z_rescore.py`, `adaptive_corrected.py` | Per-round `Z` and corrected verdicts of the adaptive attack |
| `official_only_causes.py` | Causes of official-only slack cells and the URL comparison |
| `export_cell_labels.py`, `export_adaptive_labels.py` | The label files in `data/cells/` |

Inspect each script's inputs with `python scripts/<name>.py --help`.

The real measurements used the pinned model revisions and settings in
`data/measurement-protocol.json`; these are author-reported measurement
metadata, not results of local software checks. Fresh inference requires
separately obtained model weights, suitable GPUs, reviewed inputs and a local
runtime binding. Use `python -m oracleaudit.cli bind --help` and
`python -m oracleaudit.cli measure --help` for the accepted configurations.
Model licenses and access requirements apply separately. No hosted API,
credentials or pretrained weights are bundled.

## Tests

With the virtual environment active and `PYTHONPATH` set as above:

```bash
python -m pip install 'pytest>=8,<9'
python -m pytest -q -c /dev/null -p no:cacheprovider tests
```

The tests use benign synthetic fixtures and make no model requests. Tests
requiring AgentDojo are skipped when that optional dependency is absent.
Passing software tests does not reproduce the paper's real model experiments.

The accompanying paper supplies the scientific interpretation and limitations.
Please cite it when using this code or data.
