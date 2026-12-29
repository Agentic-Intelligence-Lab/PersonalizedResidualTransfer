# PRT 复现入口

四个骨干统一使用 [Qwen 正式训练配置](ENVIRONMENT.md)。数据准备、编码、训练、推理和评分共用 CPython 3.11.15、PyTorch 2.10.0+cu128、Transformers 5.18.0 和同一份[依赖清单](requirements.txt)。[验收记录](REPRODUCIBILITY.md)单列原实验和历史复现检查各自的运行环境。模型和数据按[第三方许可](THIRD_PARTY.md)单独获取。

## 安装与核验

在 Linux x86_64 主机上准备 CUDA Toolkit 12.8、`nvcc` 和 C++ 编译器。进入仓库根目录 `PersonalizedResidualTransfer/`。`install.py` 先装 PyTorch 和 FLA，再用同一环境编译 causal-conv1d。直接让 pip 一次安装整份清单可能引入其他 PyTorch 构建版本。只查看安装计划可以运行 `python3.11 install.py --plan`。

```sh
python3.11 verify.py --manifest-only
python3.11 -m venv .venv
. .venv/bin/activate
python install.py
python preflight.py
python verify.py
```

没有可见 GPU 时用 `python preflight.py --no-device` 检查同一份依赖与模型导入。`python verify.py` 在 CPU 上运行小模型测试。`python verify.py --extended` 会增加四种层数及缓存检查。若需保留示例，运行 `python -m tests.portable --keep scratch`，可查看 `scratch/episodes.jsonl`、`scratch/answers.jsonl` 和 `scratch/scores.json`。这些文件仅用于检查程序。

运行完整的 R640。新数据只需准备成对候选、合法历史、训练目标和单独保存的评分答案。无需以前的 PRT 参数、教师权重或中间特征。

## 直接加载已有 PRT 参数

如果已有兼容的参数包，将其中的 `weights/` 目录放在仓库根目录。安装依赖后从仓库根目录运行以下命令。第一个命令只检查参数。第二个命令以 Arena 为例，一次生成 17、29、43 三个种子的结果，无需运行训练命令。

```sh
python -m prt.archive weights
python -m prt predict --bundle weights --size 0.8B --dataset arena \
  --model models/Qwen3.5-0.8B --data data --output replay/0.8B/arena
```

Qwen 和 Llama 的原版权重需自行下载。参数包只包含完整 ABC。请使用原题单和训练文件，以恢复分组与特征顺序。程序在生成全部预测之后分别核对已见和未见用户的逐种子判决摘要。重新核算电力准确率还需另行获得有权使用的评分文件。完整命令见 [CHECKPOINTS.md](CHECKPOINTS.md)。

## 换成自己的数据

照 [CUSTOM.md](CUSTOM.md) 填写 JSONL。一行是一道目标题和该用户当时可用的历史。训练题带 `chosen`，测试题不带。每条历史都要有真实选择。0 选第一项，1 选第二项。一个来源里的多条记录要共用来源编号，不能把同一段对话拆开给自己作验证。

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

## 复现主表中的 PRT 结果

按 [README.md](README.md) 从上往下执行。下载指定版本的模型、Arena、PRISM 和 Reddit。有 [EnergyBridge-Pref](https://github.com/Agentic-Intelligence-Lab/EnergyBridge-Pref) 仓库访问权限时，按 README 的指令提取指定版本的 200 户数据和独立评分文件，校验全部 8 个文件。已有授权副本时可直接按目录说明放置文件。没有电力数据时可单独运行三个文本库。详见 [DATA.md](DATA.md)。

四个骨干均运行完整方法。每次训练包含 17、29、43 三个种子。各库的均值及样本标准差见 `runs/<size>/<dataset>/score.json` 的 `groups.all.arms.ABC`。四库合并按题数加权。`reference.csv` 仅用于核对已记录的正确数。其他比较方法需要各自的实现。已知复现范围见 [REPRODUCIBILITY.md](REPRODUCIBILITY.md)。
