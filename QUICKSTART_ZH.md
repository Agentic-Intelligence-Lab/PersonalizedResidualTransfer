# PRT 复现入口

四个骨干统一使用 [Qwen 正式训练配置](docs/ENVIRONMENT.md)。数据准备、编码、训练、推理和评分共用 CPython 3.11.15、PyTorch 2.10.0+cu128、Transformers 5.18.0 和同一份[依赖清单](requirements.txt)。[验收记录](docs/REPRODUCIBILITY.md)单列原实验和历史复现检查各自的运行环境。模型和数据按[第三方许可](THIRD_PARTY.md)单独获取。

## 安装与核验

在 Linux x86_64 主机上准备 CUDA Toolkit 12.8、`nvcc` 和 C++ 编译器。下载并解压代码 ZIP，进入包含 `verify.py` 和 `prt/` 的根目录。`install.py` 先装 PyTorch 和 FLA，再用同一环境编译 causal-conv1d。直接让 pip 一次安装整份清单可能引入其他 PyTorch 构建版本。只查看安装计划可以运行 `python3.11 install.py --plan`。

```sh
python3.11 verify.py --manifest-only
python3.11 -m venv .venv
. .venv/bin/activate
python install.py
python preflight.py
python verify.py
```

没有可见 GPU 时用 `python preflight.py --no-device` 检查同一份依赖与模型导入。`python verify.py` 在 CPU 上运行小模型测试。`python verify.py --extended` 会增加四种层数及缓存检查。若需保留示例，运行 `python -m tests.portable --keep scratch`，可查看 `scratch/episodes.jsonl`、`scratch/answers.jsonl` 和 `scratch/scores.json`。这些文件仅用于检查程序。

## 第一次运行

以下命令从 Qwen3.5-0.8B 的官方预训练模型开始，在 Arena 上拟合 PRT 完整方法。无需以前的 PRT 权重、教师模型或特征缓存。下载模型和数据时保持联网。

```bash
hf download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17 --local-dir models/Qwen3.5-0.8B
bash scripts/prepare_data.sh arena
bash scripts/run_arena.sh 0.8B
```

结果在 `runs/0.8B/arena/score.json`。每次运行包含 17、29、43 三个种子。`groups.all.arms.ABC` 下的 `mean_pct` 是平均准确率，`sd_pp` 是样本标准差，单位为百分点。训练使用合法历史和不含答案的评测题单来规划来源隔离，预测结束后才读评分答案。

## 复现四库的 PRT 结果

从论文中单独的数据链接下载 EnergyBridge-Pref ZIP，放在代码目录上一级并命名为 `EnergyBridge-Pref.zip`，也可将环境变量 `ENERGY_ZIP` 设为文件的绝对路径。脚本只提取并校验 200 户基准需要的 8 个文件。不要把与它重合的 1,000 户数据池加入训练。只跑文本库时不需要电力 ZIP。

| 数据集 | 准备并检查输入 | 训练、预测和评分 |
| --- | --- | --- |
| Arena | `bash scripts/prepare_data.sh arena` | `bash scripts/run_arena.sh 0.8B` |
| PRISM | `bash scripts/prepare_data.sh prism` | `bash scripts/run_prism.sh 0.8B` |
| Reddit TL;DR | `bash scripts/prepare_data.sh reddit` | `bash scripts/run_reddit.sh 0.8B` |
| EnergyBridge-Pref | `bash scripts/prepare_data.sh energy` | `bash scripts/run_energy.sh 0.8B` |

每个库只需准备一次。已有 Arena 结果时跳过已完成的运行。可用 `bash scripts/prepare_data.sh all` 一次准备四库。按[下载说明](docs/RUNNING.md)准备其他骨干后，把表格右列中的 `0.8B` 换成 `4B`、`llama-3B` 或 `llama-8B`。加 `--dry-run` 可以只查看命令。默认模型和输出的父目录分别为 `models/` 和 `runs/`，可通过 `PRT_MODELS` 和 `PRT_RUNS` 指定其他路径。脚本拒绝覆盖已有运行目录。

同一骨干跑完四个库后，在 Bash 中执行下面的命令。汇总按题数加权，另列各库各个种子与 [存档正确数](reference.csv) 的差异。原实验环境下的结果和已知复现差异见[验收记录](docs/REPRODUCIBILITY.md)。

```bash
python compare.py runs/0.8B/{arena,prism,reddit,energy}/score.json
```

## 换成自己的数据

照 [CUSTOM.md](docs/CUSTOM.md) 填写 JSONL。一行是一道目标题和该用户当时可用的历史。训练题带 `chosen`，测试题不带。每条历史都要有真实选择。0 选第一项，1 选第二项。一个来源里的多条记录要共用来源编号，不能把同一段对话拆开给自己作验证。

```sh
set -eu
python -m prt.convert mine/episodes.jsonl mine/input
python -m prt.check --dataset custom --data mine/input
set -- --data mine/input --dataset custom --size 0.8B --model models/Qwen3.5-0.8B \
  --output runs/mine
python -m prt train "$@" --plan-queries
python -m prt predict "$@"
python -m prt.score --run runs/mine --labels private/mine.jsonl --output runs/mine/score.json
```

上面用的是真实预训练权重，需要支持 BF16 的 CUDA 环境。`--plan-queries` 会预读无答案的测试题面及已知历史，以确定还需要排除哪些来源。若要求训练时不提供任何测试文件，可去掉该选项。遇到跨用户重复题面导致已保存的折都不能安全使用时，预测会拒绝继续。单个用户或仅一两个示例不足以训练这套多层留出模型。
