# ContinualAgent

[中文说明](README.zh-CN.md) · [Experiment design](EXPERIMENTS.md) · [Results by model](matched/trial/report/measurements.csv) · [MIT license](LICENSE)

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

The verifier reconstructs the training pools, runs the tests and replays the archived model decisions. It checks the greedy choices against nine recorded scores per step, runs the simulator and compares all five reconstructed CSV tables with the originals. See `results/reproduced/` and `matched/recheck/`. The release includes training code, synthetic data and recorded outputs. Model and adapter weights are excluded. See [GPU requirements](EXPERIMENTS.md#gpu-experiments) for the boundary between replay and a fresh fit.

## What changed after training?

During historical adaptation the memory-assisted controller completed **72 of 72** orders. Only **30** left the expected stock. We then compared three ways of turning the same experience into LoRA training examples. Each fit started from the same Qwen3.8-27B NF4 parent with the same update budget. The evaluation used no retrieval or controller overrides.

| Training examples | Completed | Correct final stock and completion | Older tasks retained | Calls per new order |
| --- | ---: | ---: | ---: | ---: |
| Original success labels | 27/36 | 17/36 | 30/30 | 10.42 |
| Keep only stock-exact episodes | 31/36 | 17/36 | 30/30 | 9.94 |
| Rebuild the action sequence by replay | 36/36 | 36/36 | 29/30 | 6.00 |

Each row pools three fits on the **same 12 primary orders** and 10 older tasks. The parent completed 0/12 primary orders and retained 10/10 older tasks. The experiment tests how supervision changes behavior in this simulator. The three fits share a parent and a test panel.

Filtering discarded all low-stock demonstrations from the new task. Replaying shorter subsequences recovered valid demonstrations. All three rebuilt adapters passed development checks, but one then lost a previously solved task. On a separate panel with quantities 1–4 they reached 21/24 stock-exact completions. The primary score alone would have missed both issues.

## Follow a decision through the code

1. [The simulator](engine/dynamic_benchmark.py) exposes a public observation and nine actions. [The verifier](protocol.py) checks terminal inventory separately.
2. [Episodic memory](training/jitrl.py) estimates action advantages from earlier returns. [The controller](training/stream_runner.py) also handles repeated actions and stalled orders.
3. [The repair procedure](repair.py) searches observed training actions for the shortest continuation that passes the inventory check. [The matched design](matched/design.py) fixes sampling, older examples and evaluation cases.
4. [The training loop](matched/experiment.py) fits nine independent children from the common parent. [The audit](matched/analyze.py) checks performance after removing memory and tracks individual regressions.

To try another policy, implement a Python function that accepts a public observation and returns an action name. From the repository root, run `python -B challenge.py --policy my_policy:choose` for a function named `choose` in `my_policy.py`. Run `python -B challenge.py` for the built-in controls. See [the protocol](EXPERIMENTS.md) for split and scoring details.

## Attribution and license

The episodic controller implements ideas from [JitRL](https://arxiv.org/abs/2601.18510) in a custom simulator. The [authors' implementation](https://github.com/liushiliushi/JitRL) is a separate project. This repository's code and accompanying documentation are available under the [MIT License](LICENSE). External models and dependencies retain their own terms.
