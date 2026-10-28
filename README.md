# OracleAudit

Code and retained aggregate data for **Who Judges the Attack? Auditing Test
Oracles in an LLM-Agent Security Benchmark** (EASE 2027 submission).
The package name and documentation retain the anonymous-review identity.

OracleAudit implements reference-derived target contracts, a scripted mutation
harness for testing security oracles, corrected AgentDojo checks, attribution,
trajectory replay and the local model-measurement pipeline. Original code,
documentation and aggregate tables are released under **Apache-2.0**; see
[LICENSE](LICENSE). AgentDojo is a separately installed MIT-licensed dependency;
its notice and license are preserved in
[licenses/AgentDojo-MIT.txt](licenses/AgentDojo-MIT.txt).

## Setup

Python **3.11 or later**. Run these commands from the release directory:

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
| `src/oracleaudit/` | Contracts, mutation harness, corrected checks, attribution, replay, bootstrap intervals and local model measurement |
| `scripts/oracle_agreement.py` | Agreement analysis for matching retained runs |
| `scripts/oracle_decomposition.py` | Decomposition of oracle disagreements |
| `scripts/matched_rejections.py` | Matched rejection analysis |
| `data/mutation/mutation-v2.json` | Retained report for 7,232 constructed known-answer episodes |
| `data/paper-csv/` | Aggregate result tables, including agreement and decomposition tables |
| `data/measurement-protocol.json` | Author-reported model revisions, decoding, hardware and interval settings |
| `tests/` | Package and analysis checks using synthetic fixtures |

## Rerun constructed known-answer episodes

This executes the benchmark's simulated tools with scripted reference calls,
without an LLM or a GPU. It is not an experiment on a model agent.
After installing AgentDojo and setting `PYTHONPATH`, run:

```bash
python -m oracleaudit.cli oracle-mutation --benchmark-version v1.2.2 --output out/mutation.json
```

Compare `rows` and `summary` with `data/mutation/mutation-v2.json`. The retained
report contains 7,232 episodes and zero model requests. Report generation is
non-overwriting: use a new output filename if one already exists.

## Retained aggregate data and analysis

The CSVs preserve the paper's aggregate estimates, counts and bootstrap
intervals, including corrected and ceiling-scored counts, clean-run counts,
model pairs and template comparisons. The optional `source` column naming
internal notes is omitted; all scientific columns are preserved.

The per-cell real model trajectories, injection releases and runtime bindings
are private and are **not included**. Aggregate CSVs do not permit recomputing
all real-run statistics or independently re-scoring those trajectories.
The three analysis scripts implement those analyses for users who supply
matching retained runs. Inspect their required inputs with:

```bash
python scripts/oracle_agreement.py --help
python scripts/oracle_decomposition.py --help
python scripts/matched_rejections.py --help
```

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
python -m pytest -q -c /dev/null tests --ignore=tests/test_paper_figure_inputs.py
```

The retained `test_paper_figure_inputs.py` depends on the removed figure
scripts and is excluded from this command. The remaining tests use benign
synthetic fixtures and make no model requests. Tests requiring AgentDojo are
skipped when that optional dependency is absent. Passing software tests does
not reproduce the paper's real model experiments.

The accompanying paper supplies the scientific interpretation and limitations.
Please cite it when using this code or data; publication metadata can be added
after anonymous review.
