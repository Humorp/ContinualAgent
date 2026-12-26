# ContinualAgent

[中文说明](README.zh-CN.md) · [Experiment design](EXPERIMENTS.md) · [Results by model](matched/six_arm_report/measurements.csv) · [MIT license](LICENSE)

[Software archive v1.0.0](https://doi.org/10.5281/zenodo.25661428) · [Release notes](https://github.com/Humorp/ContinualAgent/releases/tag/v1.0.0)

**When can a tool agent stop consulting episodic memory after LoRA training?** ContinualAgent tests that question in a simulated order service. An agent can finish an order and still leave the wrong number of items in stock. This repository lets you replay those decisions, change the training examples and check which skills survive when memory is switched off.

Suppose an order takes 3 items from a stock of 5. The service asks for a stock report before it will close the order. An agent that transfers more items into inventory and then reports the new count can get a success response. The correct final stock for this task is **2**. A verifier that checks only the response would reward the unnecessary transfer.

## Try it on CPU

Use Python 3.10+ with assertions enabled. Both commands run offline with the standard library. No account, GPU or model download is required.

```bash
git clone https://github.com/Humorp/ContinualAgent.git
cd ContinualAgent
python -B demo.py
python -B verify.py
```

The demo runs 24 live tasks with a deliberately limited scripted policy. It compares that policy alone, with exploration, and with exploration plus episodic memory. It prints a decision where score adjustment changes the selected tool. This small example is separate from the 27B study.

The verifier reconstructs the training pools, runs the tests and replays the archived model decisions. It checks the greedy choices against nine recorded scores per step, runs the simulator and compares five original and seven expanded CSV tables with the originals. See `results/reproduced/` and `matched/recheck/`. The release includes training code, synthetic data and recorded outputs. Model and adapter weights are excluded. See [GPU requirements](EXPERIMENTS.md#gpu-experiments) for the boundary between replay and a fresh fit.

## The same inventory can hide different policies

A memory-assisted controller completed 72 simulated orders. In 42 cases it also moved stock that the customer never requested. We followed those decisions into the training data and compared six ways to supervise a child adapter. Each run started from the same Qwen3.8-27B NF4 parent. All evaluations below used greedy decisions with memory, exploration and overrides off.

| Training condition | Completed | Stock-exact | Finish immediately after reporting | Calls/order | Earlier tasks retained | Small orders, exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original labels | 27/36 | 17/36 | 0/36 | 10.42 | 30/30 | 13/24 |
| Filter entire episodes | 31/36 | 17/36 | 0/36 | 9.94 | 30/30 | 12/24 |
| Replace the response to the error | 36/36 | 27/36 | 0/36 | 9.17 | 30/30 | 21/24 |
| Also correct the state paired with finish | 36/36 | 36/36 | 24/36 | 8.00 | 29/30 | 19/24 |
| Rebuild the sequence, single report | 36/36 | 36/36 | 36/36 | 6.00 | 29/30 | 21/24 |
| Rebuild the sequence, triple report | 36/36 | 36/36 | 36/36 | 6.00 | 29/30 | 21/24 |

**What changed in the follow-up?** Replacing 15 action targets taught all three models to report stock when the service requested reconciliation. None immediately finished. We then kept all 288 labels and their positions fixed and corrected the observations in 22 existing finish examples. All nine inventory errors disappeared on the primary panel. Yet one model attempted three unnecessary transfers per order. The service rejected all 36 attempts. That model used all twelve calls on every primary order.

Each row pools three fits on the same 12 primary orders, 10 older cases and 8 small orders. The new interventions reuse the original evaluation panel. The [six-condition report](matched/six_arm_report/summary.csv) covers **18 children and one parent on 43 shared cases**, including development. The 817 records are repeated evaluations. [Per-order comparisons](matched/six_arm_report/changes.csv) show gains and regressions. The [identifier study](results/paired/) is a separate experiment.

## Follow a decision through the code

1. [The simulator](engine/dynamic_benchmark.py) exposes a public observation and nine actions. [The verifier](protocol.py) checks terminal inventory separately.
2. [Episodic memory](training/jitrl.py) estimates action advantages from earlier returns. [The controller](training/stream_runner.py) also handles repeated actions and stalled orders.
3. [The repair procedure](repair.py) searches observed training actions for the shortest continuation that passes the inventory check. [The matched design](matched/design.py) fixes sampling, older examples and evaluation cases.
4. [The training loop](matched/experiment.py) fits nine children in the original comparison. [Ablations](matched/ablation.py) and [successor-state supervision](matched/successor.py) add nine more. [The audit](matched/analyze_successor.py) checks performance after removing memory and tracks individual regressions.

To try another policy, implement a Python function that accepts a public observation and returns an action name. From the repository root, run `python -B challenge.py --policy my_policy:choose` for a function named `choose` in `my_policy.py`. Run `python -B challenge.py` for the built-in controls. See [the protocol](EXPERIMENTS.md) for split and scoring details.

## Attribution and license

For the code and recorded decisions used in this study, cite Shang, K. (2026). *ContinualAgent: Auditing Episodic Memory Retirement in Tool Agents* (v1.0.0) [Software]. Zenodo. [https://doi.org/10.5281/zenodo.25661428](https://doi.org/10.5281/zenodo.25661428)

The [release](https://github.com/Humorp/ContinualAgent/tree/v1.0.0) differs from the manuscript's snapshot `b01337d` only in `CITATION.cff`. To replay that release, run `git switch --detach v1.0.0` in a fresh clone before running `python -B verify.py`.

The episodic controller implements ideas from [JitRL](https://arxiv.org/abs/2601.18510) in a custom simulator. The [authors' implementation](https://github.com/liushiliushi/JitRL) is a separate project. This repository's code and accompanying documentation are available under the [MIT License](LICENSE). External models and dependencies retain their own terms.
