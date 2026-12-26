# How to audit memory retirement

The experiment asks whether a child adapter can act without access to earlier episodes. The evidence spans three different evaluations. Keep their denominators separate.

| Evaluation | Unit of comparison | Files |
| --- | --- | --- |
| Historical adaptation | Three streams of 24 orders per controller | [Compact actions](data/historical.jsonl) and [audit](audit.py) |
| Identifier intervention | 36 orders × four identifier views × two policies | [Paired records](results/paired/) |
| Matched supervision | One parent and 18 children, each facing the same 43 cases | [Design](matched/trial/design.json), [scores](matched/trial/rollouts.jsonl) and [six-arm results](matched/six_arm_report/) |

## A single order

The policy sees the public service state and chooses among nine tools. It can inspect the schema, query inventory through either API version, submit an order through either version, request approval, transfer stock, report stock or finish. Only the simulator knows the applicable rules and the inventory ledger. An episode has a budget of 12 actions.

On sufficiently stocked reconciliation tasks, **stock-exact** requires both successful completion and final stock equal to initial stock minus the order quantity. A low-stock case starts with enough for one order but less than twice the order quantity. A second inventory check after the purchase can make this look like a shortage. A needless transfer then changes the final ledger. The historical controller made this mistake in all 42 low-stock cases. Older tasks use their own success criterion because some require restocking.

## How the agent uses experience

[The memory module](training/jitrl.py) stores the abstract state, action, immediate reward, discounted return and episode number. [The stream runner](training/stream_runner.py) uses a discount of 0.5. It retrieves up to 30 earlier steps with a token-set Jaccard score of 1.0. The state value is the mean return over these neighbors. An observed action's value is the mean over neighbors that took that action. Unobserved actions may receive an exploration bonus.

The controller subtracts the state value from each action value, divides by the largest absolute advantage when nonzero, and adds twice the normalized advantage to the base score. A loop guard and a separate exploration rule can override the choice on stalled orders. The exploration-only control isolates part of this effect. Historical completion counts were 0/72 for the base policy, 60/72 with exploration and 72/72 with exploration and memory. The corresponding stock-exact counts were 0, 23 and 30.

The identifier intervention holds quantities, stock and business rules fixed. The earlier children completed 0/36 orders with the original identifiers and 35/36 when both identifiers changed. Only 12 of those 35 completions were stock-exact. These earlier children came from a separate training protocol. This comparison motivates the use of opaque identifiers in the matched study.

## How training labels change

All current-rule examples come from adaptation tasks. **Original** uses the historical labels. **Filtered** drops episodes with incorrect final stock. **Rebuilt** preserves the interaction up to the first reconciliation error, then tests increasingly long ordered subsequences of the recorded continuation. The first successful stock-exact sequence supplies examples. The search requires a resettable simulator. It cannot invent an action that was absent from the trace.

Each block uses one sampling seed (17, 29 or 43). Each child receives 64 current examples and 32 older examples. Within a block the older examples occupy the same positions across all conditions. Smaller pools are reshuffled and reused. Equal example counts leave room for differences in state coverage and label frequency. The experiment measures the combined effect of those changes. See [actual examples](matched/trial/inputs/) and [original per-fit coverage](matched/trial/report/fits.csv).

Each fit starts from the same parent and a fresh AdamW optimizer. Training uses 24 updates, gradient accumulation of four, learning rate 0.0001, gradient clipping at 1.0 and cross-entropy over the nine action digits. Only 942,080 LoRA parameters are trainable. Evaluation selects the largest action score with learning and memory disabled.

## Three follow-up interventions

The initial nine fits compared original, filtered and rebuilt (tripled report) demonstrations. The follow-ups were motivated by those results and reused the same panel. Each task block is tied to one seed, so block differences include the demonstration stream as well as sample order. All 18 children start from the same parent. Each batch contains 96 examples.

| Key | Within-block intervention | Recorded scores |
| --- | --- | --- |
| original, filtered, rebuilt | First comparison, three treatments × three blocks | [430 rollouts including the parent](matched/trial/rollouts.jsonl) |
| single | Drop two repeated reports per reconstructed episode before sampling. This also redistributes the other examples. | [Second comparison](matched/ablation_trial/rollouts.jsonl) |
| replace | Change 7, 3 and 5 next-action labels from inventory_v2 to report_stock at the first reconciliation error. Keep inputs fixed. | [258 rollouts for single and replace](matched/ablation_trial/rollouts.jsonl) |
| successor | Starting with the replace batches, replay each order behind an existing current-rule finish example. Report immediately on the first error. Use the resulting observation in that example, keeping all target digits and positions fixed. | [129 rollouts](matched/successor_trial/rollouts.jsonl) |

The successor condition changes 11, 4 and 7 input states. These are the existing finish slots in each batch. The report and finish slots need not refer to the same orders. A new observation can differ in several fields, including the last error, remaining steps and stock. The comparison does not isolate any one field.

The column test_new_finish_next counts a direct report at the first reconciliation request followed immediately by finish. The transfer_attempts columns count every request. The transfer_rejected columns count the specific TRANSFER_NOT_NEEDED response. The transfers columns count successful post-order stock increases. On the primary panel one successor fit attempted 36 transfers, all rejected, while both reconstructed conditions made zero attempts. Read [the action paths](matched/six_arm_report/episodes.csv) alongside the [per-fit table](matched/six_arm_report/measurements.csv).

## When to accept a child

The development gate requires 8/8 stock-exact new orders and retention of every old development case solved by the parent, with at least one such case. The audit independently checks all 12 primary orders with quantities 5–10 and all ten older tasks. An additional eight orders use quantities 1–4 and fresh identifiers. This secondary panel does not influence acceptance. The five older task types cover stable orders, stock reports, approval and stock drift across two API versions.

All three fits in each of rebuilt, single and successor passed development. Two per condition passed the primary and retention checks. The gate has no tool-cost condition. See [per-episode decisions](matched/six_arm_report/episodes.csv) and [paired changes](matched/six_arm_report/paired.csv). No adapter is automatically deployed and the evaluation never deletes memory.

## Replaying the records

```bash
python -B reproduce.py
python -B -m unittest discover -s tests -v
python -B matched/test_design.py
python -B matched/analyze.py
python -B matched/test_ablation.py
python -B matched/test_successor.py
python -B matched/analyze_successor.py
```

[verify.py](verify.py) runs those commands and compares five original and seven six-condition tables with the archive. Keep the byte representation of frozen inputs and evaluation scripts intact. The replay checks metadata, score-to-action consistency and simulator outcomes. It cannot recompute logits or tensor changes from absent weights. A separate [scripted challenge](challenge.py) pairs two rules under identical identifiers and evaluates policy responses to tool feedback. Its development gate is specific to that challenge.

## GPU experiments

The historical parent adapter and base model are external prerequisites. The repository alone supports the CPU audit and live scripted tasks. The [package versions](data/environment.json), [backbone fingerprints](data/backbone.json) and [adapter fingerprints](data/adapters.json) identify the recorded setup. The loader expects the local sharded NF4 checkpoint with its tokenizer and configuration. The original parent requires both `adapters/parent/adapter_config.json` and `adapters/parent/adapter_model.safetensors`. The design checks the parent hash if present. A different parent requires a separate study with new provenance.

When those inputs are available, run the CPU reconstruction first. Use a fresh checkout for a new trial and replace the model path below with the local checkpoint directory.

```bash
python -B reproduce.py
python -B matched/experiment.py --model /path/to/local/checkpoint
python -B matched/ablation.py --model /path/to/local/checkpoint
python -B matched/successor.py --model /path/to/local/checkpoint
python -B matched/analyze_successor.py --local
```

The training loop reuses frozen hidden states across identical prompts. It checks cached and uncached scores and gradients on the first example. Local runs resume from their own files under `matched/trial/fits/` and `matched/trial/eval/`, with analogous subfolders in `ablation_trial` and `successor_trial`. Use only trusted local checkpoints. The local audit requires all adapter binaries and recomputes their parameter distances. It writes to `matched/local_report/`. The default audit always reads the archived records.
