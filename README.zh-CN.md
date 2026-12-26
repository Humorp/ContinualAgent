# ContinualAgent

[English](README.md) · [实验设计](EXPERIMENTS.md) · [各模型结果](matched/six_arm_report/measurements.csv) · [MIT 许可](LICENSE)

[软件归档 v1.0.0](https://doi.org/10.5281/zenodo.25661428) · [发布说明](https://github.com/Humorp/ContinualAgent/releases/tag/v1.0.0)

**工具型智能体把经验学进 LoRA 之后，什么时候可以停用外部记忆？** 这个项目用模拟订单服务检验三个问题。模型能否在规则变化后借助经验完成订单，能否在关闭记忆后独立完成同类任务，以及学习新规则后能否保留旧能力。

假设仓库有 5 件商品，订单需要 3 件。新规则要求智能体在结束订单前上报库存。智能体如果先额外调货，再如实上报，也可能收到成功响应。但这笔订单无需调货，最终库存应当是 **2 件**。如果只看接口是否返回成功，训练程序就可能把多余的调货动作当成正确示范。

## 在本机运行

使用 Python 3.10 或更高版本，保持默认的断言检查。下面两个程序只用标准库，下载仓库后就可以离线运行。

```bash
git clone https://github.com/Humorp/ContinualAgent.git
cd ContinualAgent
python -B demo.py
python -B verify.py
```

`demo.py` 用一套简单的脚本策略实时执行 24 道任务，对照基础策略、加入探索、加入探索和经验记忆三种设置。输出会显示完成量、库存正确量、工具调用次数，以及一次记忆修正改变动作选择的实例。这个演示与下方 27B 实验分开计分。

`verify.py` 从记录中重建训练样本，运行测试，检查每步选择的动作是否符合九个候选分数，再把动作交给模拟器执行。程序最终逐项比对原始实验的五张表与扩展实验的七张表。历史复核结果写入 `results/reproduced/`，对照实验的复核结果写入 `matched/recheck/`。仓库提供训练代码、合成任务和决策记录，未分发模型及适配器权重。重新训练需要另备原始父适配器和兼容的基座权重，详见[实验说明](EXPERIMENTS.md#gpu-experiments)。

## 为什么库存正确还要看操作过程？

带记忆和探索的控制器完成了 72 笔训练订单，其中 42 笔多调了货。我们沿着这些操作追踪训练样本，比较了六种训练方案。每个子模型都从同一份 Qwen3.8-27B NF4 父 LoRA 开始训练，评测时关闭记忆、探索和控制器干预。

| 训练方式 | 订单完成 | 完成且库存正确 | 直接上报后立即结束 | 平均调用 | 旧任务保持 | 小数量订单正确 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原始经验 | 27/36 | 17/36 | 0/36 | 10.42 | 30/30 | 13/24 |
| 过滤整条轨迹 | 31/36 | 17/36 | 0/36 | 9.94 | 30/30 | 12/24 |
| 仅改纠错动作 | 36/36 | 27/36 | 0/36 | 9.17 | 30/30 | 21/24 |
| 再修正结束示范所用的状态 | 36/36 | 36/36 | 24/36 | 8.00 | 29/30 | 19/24 |
| 完整重建，单次上报示范 | 36/36 | 36/36 | 36/36 | 6.00 | 29/30 | 21/24 |
| 完整重建，三次上报示范 | 36/36 | 36/36 | 36/36 | 6.00 | 29/30 | 21/24 |

只改 15 条动作标签后，三个模型遇到对账提示都会直接上报，但没有一次紧接着结束订单。接下来我们保留全部 288 条标签和排列顺序，只把 22 条结束示范的输入换成上报后真正看到的状态。主测试中的 9 次库存错误全部消失，其中一个模型却在每笔订单中额外请求调货三次。服务拒绝了全部 36 次调货，它每次都用满 12 步才结束。

每行汇总三个训练种子对同一组 12 道主测试题、10 道旧题和 8 道小数量订单的表现。补充实验沿用已看过结果的测试面板。加上开发题，共有 19 个策略在相同的 43 道题上产生 817 条评测记录。可查看[六组汇总](matched/six_arm_report/summary.csv)、[逐题变化](matched/six_arm_report/changes.csv)和[失败案例](matched/six_arm_report/failures.csv)。更早的[标识符实验](results/paired/)单独计分。

## 从哪里读代码

先看[订单模拟器](engine/dynamic_benchmark.py)和[独立评分](protocol.py)，了解智能体可见的信息和验收条件。接着看[经验记忆](training/jitrl.py)如何利用历史回报调整工具得分，以及[控制器](training/stream_runner.py)如何处理停滞和重复动作。最后可沿着[轨迹重建](repair.py)、[训练样本生成](matched/design.py)、[LoRA 训练](matched/experiment.py)和[无记忆评测](matched/analyze_successor.py)追踪一条经验的去向。

运行 `python -B challenge.py` 可以比较内置策略。在项目根目录创建 `my_policy.py`，编写接收公开状态、返回工具名称的 `choose` 函数，再运行 `python -B challenge.py --policy my_policy:choose`，即可测试自己的策略。

## 软件引用与许可

引用本研究的代码和评测记录时，请使用对应版本的软件 DOI。

Shang, K. (2026). *ContinualAgent: Auditing Episodic Memory Retirement in Tool Agents* (v1.0.0) [Software]. Zenodo. [https://doi.org/10.5281/zenodo.25661428](https://doi.org/10.5281/zenodo.25661428)

[发布版](https://github.com/Humorp/ContinualAgent/tree/v1.0.0)与论文所列提交 `b01337d` 仅在引用文件 `CITATION.cff` 上有差异。要复核归档版本，请在新克隆的仓库中先运行 `git switch --detach v1.0.0`，再运行 `python -B verify.py`。

经验模块参考 [JitRL 论文](https://arxiv.org/abs/2601.18510)的思路独立实现。[原作者仓库](https://github.com/liushiliushi/JitRL)提供了原研究的代码。本项目代码和随附说明采用 [MIT 许可](LICENSE)，外部模型和依赖各自遵循原许可。
