# 中文电商售后 Agent

用户同时提出退货和撤单、随后只批准其中一项时，系统需要把授权绑定到具体请求。提交超时后，系统还要查明工单是否已经写入。本项目提供可执行的合成订单环境、SQLite 工具、Qwen2.5-0.5B 的监督微调实验，以及根据回执筛选工具和根据预期信息价值选择追问的两种策略。

## 五分钟回放一笔工单

在仓库根目录使用 Python 3.11 或更新版本。以下命令只用标准库，可离线运行。

```sh
PYTHONPATH=src python3 -B -m sales_agent.replay \
  --tasks data/tasks/heldout.jsonl --trace results/lora/traces.jsonl \
  --task-id heldout-009 --resume-demo
```

这条合成对话中，转人工工单已经写入，工具却返回超时。回放会在超时点关闭并重开 SQLite，用原请求号查到已提交，核验只产生一笔写入。逐轮动作来自已保存的模型输出。另一个入口会现场运行有限状态的信息价值策略，打印每步如何比较追问、查询和办理动作。

```sh
python3 -B voi-aftersales/aftersales_demo.py list
python3 -B voi-aftersales/aftersales_demo.py demo
python3 -B voi-aftersales/aftersales_demo.py verify
PYTHONPATH=src python3 -B -m unittest discover -s tests
```

## 实验结果

| 实验 | 同题对照 | 留出集结果 |
| --- | --- | --- |
| LoRA 监督微调 | 用已通过执行校验的 288 条训练轨迹构造 1,586 个动作前缀，对照同基座少样本提示 | 60 条合成对话严格办结由 0/60 增至 23/60。同期固定规则工作流为 60/60。[训练和评测报告](results/RESULTS.md) |
| 双请求授权 | 同一初始适配器、相同监督词元预算，普通继续微调与定向微调对照 | 在两笔请求均已建立的 8 对授权互换状态中，首次选对提交工具和请求号由 8/16 增至 16/16。[配对条件与完整对话结果](v12/results/dual_request/REPORT.md) |
| 状态驱动的工具约束 | 同一 LoRA 权重，分别改变输出格式、可见上下文、两者组合或动作候选 | 另取 12 条合成对话，从首句运行。原方案与仅约束格式均办结 2/12；结合授权和回执筛选候选后办结 8/12。10 条应写工单的对话中，目标写入由 4/10 增至 10/10。[五种条件的逐项比较](v12/results/github_optimization/REPORT.md) |
| 信息价值决策 | 根据显式概率和工具成本比较追问、只读查询与直接办理，对照固定查库等策略 | 默认成本下，额外 12 条合成对话中，冻结信息价值策略和固定查库都办结 12/12，应写工单均为 9/9。两者的平均模拟净效用分别为 0.8542 和 0.8508。[逐条件结果](voi-aftersales/architecture/results/comparison.json) |

完整办结同时核对最终回复、操作日志和数据库终态。每项实验分别报告自己的任务与分母。订单、用户、授权回执和成本均出自本地模拟器。信息价值实现参考[董等的论文](https://aclanthology.org/2026.acl-long.1987/)，用有限状态和显式概率重算下一步动作的期望效用。

## 复算与代码入口

```sh
python3 -B v12/demo/summarize_github.py
python3 -B v12/demo/summarize_dual.py
```

这两个脚本会从已保存的动作、工具回执及 SQLite 终态重新计分，写回对应结果目录中的统计 JSON 和 CSV。只查看结果可直接打开[五臂实验统计表](v12/results/github_optimization/independent_audit.csv)和[授权实验统计表](v12/results/dual_request/core_results.csv)。

- [工具与数据库](src/sales_agent/environment.py)、[对话循环](src/sales_agent/runner.py)、[成功判定](src/sales_agent/evaluation.py)。
- [监督数据构造](src/sales_agent/experiment.py)、[LoRA 与目标词元损失](src/sales_agent/model.py)、[定向继续训练](v12/train/train_dual.py)。
- [请求授权守卫](v11/scope_gate.py)、[状态动作候选](v12/demo/action_contract.py)、[LLGuidance 约束解码](v12/demo/mlx_schema.py)。
- [信息价值计算](voi-aftersales/architecture/decision.py)、[售后工具与业务状态](voi-aftersales/architecture/aftersales.py)、[信息源选择](voi-aftersales/architecture/service_decision.py)。

## 重新训练初版 LoRA

原实验使用 Apple Silicon 和 MLX。需要生成新权重时，可在新的模型环境安装[原实验依赖](requirements-model.txt)，从公开来源下载固定版本的基座，并将训练输出保存在本地目录。

```sh
export PYTHONPATH=src
python3 -m pip install -r requirements-model.txt
python3 -m sales_agent.model fetch --output local/qwen2.5
python3 -m sales_agent.experiment prepare --tasks local/tasks --data local/sft
python3 -m sales_agent.model train --model local/qwen2.5 --data local/sft \
  --adapter-path local/adapter --iters 420 --batch-size 4 --num-layers 16 \
  --rank 8 --scale 16 --learning-rate 0.0002 --seed 42 --max-seq-length 2048 \
  --steps-per-report 10 --steps-per-eval 105 --val-batches 24
python3 -m sales_agent.experiment evaluate --policy model --tasks local/tasks/heldout.jsonl \
  --model local/qwen2.5 --adapter local/adapter --output local/evaluation
```

可核对[基座来源及权重指纹](results/model-source.json)和[训练参数记录](results/adapter/training_run.json)。此发布树包含训练方法、合成任务、轨迹与分数。预训练权重、适配器权重、第三方依赖二进制和本机运行缓存由需要它们的运行环境单独准备。离线回放检查模型输出记录及工具执行，不会重新运行语言模型推理。
