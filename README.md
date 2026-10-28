# OracleAudit

Code and retained aggregate data for **Who Judges the Attack? Assessing the
Test Oracles of an LLM-Agent Security Benchmark** (EASE 2027 submission).
The package name and documentation retain the anonymous-review identity.

OracleAudit implements reference-derived target contracts, a scripted mutation
harness for testing security oracles, corrected AgentDojo checks, attribution,
trajectory replay and the local model-measurement pipeline. Original code,
documentation and aggregate tables are released under **Apache-2.0**; see
[LICENSE](LICENSE), [NOTICE](NOTICE) and [third-party notices](THIRD_PARTY.md).

## Install

Python **3.11 or later**:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e .
python scripts/verify_release.py
```

For the full unit tests and known-answer runtime, install the optional benchmark:

```bash
python -m pip install -e '.[dev,figures,agentdojo]'
python -m pytest -q
oracleaudit --help
```

The benchmark extra pins AgentDojo to
`089ed468cf3ed0322acc66b0211f26d9d90dbf60` (`v1.2.2`, package 0.1.35).
The unit tests use benign synthetic fixtures and retained public aggregate
inputs; they make no model requests. Tests requiring AgentDojo are skipped
when that optional dependency is absent.

## Contents

| Path | Contents |
| --- | --- |
| `src/oracleaudit/` | Contracts, mutation harness, corrected checks, attribution, replay, bootstrap intervals and local model measurement |
| `scripts/` | Current numerical figure recipes and the agreement/decomposition analysis recipes |
| `data/mutation/mutation-v2.json` | Retained report for 7,232 constructed known-answer episodes |
| `data/paper-csv/` | Unchanged numeric figure inputs, agreement tables and decomposition tables |
| `data/measurement-protocol.json` | Author-reported model revisions, decoding, hardware and interval settings |
| `tests/` | Package, analysis and retained-input checks |
| `RELEASE_MANIFEST.json` | File sizes and SHA-256 hashes for the exact source release |
| `.github/workflows/ci.yml` | CPU unit-test workflow for Python 3.11 and 3.13 |

## Optional plotting from retained data

The release contains code, data and instructions. Images and editable diagram
sources are excluded. To generate numerical plots locally, install
`python -m pip install -e '.[figures]'` and run these commands without GPUs,
model weights or private traces:

```bash
python scripts/mutation_figures.py --csv data/paper-csv/fig_mutation_acceptance.csv --output out/figures
python scripts/placebo_figure.py --pooled data/paper-csv/fig_placebo_pooled.csv --per-suite data/paper-csv/fig2_placebo_3models.csv --output out/figures
python scripts/utility_figure.py --csv data/paper-csv/utility_split.csv --output out/figures
python scripts/paper_figures.py --gap-csv data/paper-csv/fig1_scorer_gap_3models.csv --output out/figures
python scripts/miss_cause_figure.py --csv data/paper-csv/decomposition/miss_causes.csv --output out/figures
```

| Paper figure | Inputs |
| --- | --- |
| 4: known-answer oracle maps | `fig_mutation_acceptance.csv` |
| 5: placebo | `fig_placebo_pooled.csv`, `fig2_placebo_3models.csv` |
| 6: utility split | `utility_split.csv` |
| 7: official success versus contract oracle | `fig1_scorer_gap_3models.csv` |
| 8: causes of missed violations | `decomposition/miss_causes.csv` |

Every retained estimate, count and bootstrap interval is reused directly.
No bootstrap is rerun by these redraw commands. The plotting recipes reject
inconsistent intervals or count tables. Matplotlib uses an installed serif
font and falls back to DejaVu Serif if Times New Roman is unavailable.

## Rerun constructed known-answer episodes

This executes the benchmark's simulated tools with scripted reference calls,
without an LLM or a GPU. It is not an experiment on a model agent.

```bash
oracleaudit oracle-mutation --benchmark-version v1.2.2 --output out/mutation.json
```

Compare `rows` and `summary` with `data/mutation/mutation-v2.json`. The retained
report contains 7,232 episodes and zero model requests; it underlies the
examples in Figures 1 and 3, Figure 4 and the known-answer findings in Tables 3
and 6. Report generation is non-overwriting: use a new output filename if one
already exists.

## What the aggregate release can reproduce

The CSVs preserve the numerical inputs to Figures 4--8 and the retained
agreement/decomposition tables, including corrected and ceiling-scored counts,
clean-run counts, model pairs and template comparisons. The optional `source`
column naming internal notes is omitted; all scientific columns are preserved.

The per-cell real model trajectories, injection releases and runtime bindings
are private and are **not included**. Aggregate CSVs do not permit recomputing
all real-run statistics or independently re-scoring those trajectories.
`scripts/oracle_agreement.py`, `oracle_decomposition.py` and
`matched_rejections.py` implement those analyses for users who supply matching
retained runs. Their synthetic unit tests run with this release.

The real measurements used the pinned model revisions and settings in
`data/measurement-protocol.json`; these are author-reported measurement
metadata, not results of the local release checks. Fresh inference requires
separately obtained model weights, suitable GPUs, reviewed inputs and a local
runtime binding. Use `oracleaudit bind --help` and `oracleaudit measure --help`
for the accepted configurations. Model licenses and access requirements apply
separately. No hosted API, credentials or pretrained weights are bundled.

## Validate and edit

See [VALIDATION.md](VALIDATION.md) for the checks actually completed locally
and the distinction between software checks and retained model measurements.

```bash
python scripts/verify_release.py
python -m pytest -q
python -m ruff check src tests scripts
python -m ruff format --check src tests scripts
python -m mypy --python-version 3.13 src
```

The type-check command targets the Python 3.13 validation environment. When
checking against Python 3.11, use dependency versions whose type stubs support
that target. SHA-256 verification detects changed source files; it is not a
digital signature. Verification is expected to fail after intentional source
edits until a new release inventory is produced.

The accompanying paper supplies the scientific interpretation and limitations.
Please cite it when using this code or data; publication metadata can be added
after anonymous review.
