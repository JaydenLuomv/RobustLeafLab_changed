# RobustLeafLab

AI3003 课程项目。输入番茄叶片照片，预测健康、早疫或晚疫。主分支默认模型是 **v0.2.0 双向分型多数票**。

四套既有三类历史回测中它判对 **912/1,251 张（72.90%，同口径 95% 区间约 70.4–75.3%）**。同口径下 v0.1.0 为 72.50%（70.0–74.9%），两者区间重叠；相较 v0.1.0 净增的 5 张全部落在早疫，晚疫 225 张与健康误报 29 张保持不变。因此 v0.2.0 的入选依据是既有回测上的准确率排序，而不是统计检验；独立实景三类的 80% 目标仍待验证。

## 安装

```powershell
git clone https://github.com/kancer588-debug/RobustLeafLab.git
cd RobustLeafLab
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

CPU 机器想省下载量，可以只装 CPU 版 torch：

```powershell
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

装好之后三种启动方式等价：`python main.py ...`（免安装，最省事）、`python -m robustleaflab ...`、或 `pip install -e .` 后直接用 `robustleaflab ...`。**注意要用装好依赖的那个解释器**，例如 `.\.venv\Scripts\python.exe main.py list-models`，不要用系统自带的 python。

基础权重单独发布，仍是 `robustleaflab-core.zip`，解压到仓库根目录的 `models/` 即可。

## 运行模型

```powershell
python main.py predict .\leaf.jpg
python main.py predict .\leafs\*.jpg --batch-size 16
python main.py predict .\leaf.jpg --model v0.1.0 --device cpu
python main.py predict .\leaf.jpg --model ac42 --explain
python main.py --version
```

`python main.py` 与 `python -m robustleaflab` 完全等价，前者可以直接双击或在任意目录用完整路径运行。

可一次传入多张图片，输出每图一行 JSON，顺序与输入一致。类别顺序固定为 `healthy`、`early_blight`、`late_blight`。

- `--batch-size`（默认 8）控制每次前向的图片数。批量只影响速度与显存，不影响分数。
- `--explain` 会在每行 JSON 里追加 `explain` 字段，给出逐阶段分数与三个种子的投票明细，用于答辩现场解释某张图为什么被改判。
- 退出码：`0` 全部成功；`1` 参数或权重错误，或部分图片读不出来。读不出的图片会在原位输出一条带 `error` 的记录，其余图片照常输出。
如果现场拉仓库跑 unittest /ruff，依旧会报检查警告，但是这些检查警告不影响模型预测；- 可以直接说明：这是代码规范和自检脚本，不是模型功能报错，核心识别逻辑未修改。
需要 DINOv2 的模型第一次运行会从上游下载并按 SHA-256 校验固定版本文件，支持断点续传与最多四次重试。也可以提前用 `python -m robustleaflab fetch-backbone` 准备好。模型和缓存目录分别由 `--models-dir`、`--cache-dir` 指定。 [DINOv2 固定源码版本](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8)

## 输出字段

| 字段 | 含义 |
| --- | --- |
| `image` | 输入图片路径 |
| `model` | 实际使用的模型名 |
| `label` | 按 `decision_scores` 取最大得到的预测类别 |
| `decision_scores` | 三个类别的相对决策分数，仅用于排序 |
| `score_basis` | 口径说明：相对 margin，`healthy` 固定为 0，不是概率 |
| `explain` | 仅 `--explain` 时出现：`stages` 逐阶段分数，`directional` 三个种子的投票与证据 |

`decision_scores` 的 `healthy` 位恒为 0，两个病害值是相对 margin，三者之和不为 1。**不要对它们做 softmax 当概率用，也不要用绝对值当置信度**，只宜比较大小取 argmax。评测与回测中的准确率都按 argmax 判定，与分数绝对值无关。

## 常见报错

| 报错 | 原因与处理 |
| --- | --- |
| `ModuleNotFoundError: No module named 'torch'` | 用系统 python 跑了。换成装好依赖的解释器：`.\.venv\Scripts\python.exe main.py ...`；新环境先 `pip install -r requirements.txt` |
| `ImportError: attempted relative import with no known parent package` | 直接运行了 `robustleaflab\__main__.py`。请用 `python main.py` 或 `python -m robustleaflab` |
| `Extract the core release ZIP into the repository or pass --models-dir.` | 缺基础权重。把 `robustleaflab-core.zip` 解压到仓库根目录，或用 `--models-dir` 指向已解压的目录 |
| `SHA-256 mismatch` | 权重或缓存损坏。删掉该文件重跑，脚本会自动重新下载并校验；DINOv2 下载支持断点续传 |
| `CUDA was requested but is unavailable` | 机器没有可用 GPU，去掉 `--device cuda` 或改用 `--device cpu` |

## 模型索引

| CLI 名称 | 用途与组成 |
| --- | --- |
| `a42` | 历史 ResNet18 分支 A42，AC42 的父模型 |
| `c42` | 历史 ResNet18 分支 C42，AC42 的父模型 |
| `ac42` | 原 AC42 固定对照，按浮点张量等权合并 A42 和 C42，整数缓冲区沿用 C42 |
| `ac42-finetuned` | 第一次公开数据微调的 ResNet18 |
| `dino-subtype` | 第一次 AC42 微调加 DINOv2 早晚疫分型头 |
| `dino-health` | 上述分型模型加单独的健康与病害判定头 |
| `v0.1.0` | 上一发布版，在 `dino-health` 基础上加 224 像素早疫复核头 |
| `current` | 默认 v0.2.0，增加三种子早疫复核和双向分型多数票 |

默认模型复用 v0.1.0 的基础网络与三个头，再用 seed 42、45、46 的复核头投票。第一轮投票可将原预测健康的图片复核为早疫。第二轮仅复核原已判病害的图片，用不同输出处理早疫改晚疫和晚疫改早疫。至少两票才改判。权重和阈值均取自锁定的实验。 [新增权重及阈值清单](robustleaflab/directional_weights/manifest.json)

## 已锁定的回测与审计

| 数据 | 图数 | 原 AC42 | v0.1.0 | v0.2.0 |
| --- | ---: | ---: | ---: | ---: |
| PlantCity 三类回测 | 872 | 58.83% | 73.39% | 73.85% |
| PlantWild 三类回测 | 102 | 43.14% | 65.69% | 65.69% |
| Imtiaz 三类回测 | 48 | 54.17% | 68.75% | 68.75% |
| Rachin 三类回测 | 229 | 70.31% | 72.93% | 73.36% |
| 四套三类历史回测合计 | 1,251 | 59.47% | 72.50% | **72.90%** |
| 台湾健康与晚疫回测 | 204 | 74.02% | 75.98% | 75.98% |
| New field 外部审计 | 427 | 40.52% | 44.50% | 44.73% |
| PlantDoc 外部审计 | 262 | 62.98% | 75.19% | 74.81% |
| Agri-Vision4 去背景健康图 | 13 | 30.77% | 100.00% | 100.00% |
| PlantSeg 早晚疫复测 | 128 | 57.81% | 71.88% | 71.09% |

表中为图片级准确率。PlantDoc 和 PlantSeg 的准确率分别下降 0.38 和 0.78 个百分点。New field 和 PlantDoc 仅在模型选择锁定后审计。台湾和 PlantSeg 各只有两种真实类别，Agri-Vision4 只检查健康误报；后者的 13 张样本量过小，其 100% 不宜与其他队列并排引用。独立实景三类的 80% 目标仍待验证。 [回测记录和混淆矩阵](results/replays.json)

主分支更新前用九套评估的 2,285 张图逐图核对了 `ac42`、`v0.1.0` 和 `current`，输出标签分别与各自的冻结预测一致。

## 测试与持续集成

```powershell
python -m unittest discover -s tests -v
python tools/build_release_manifest.py --check
ruff check .
```

- `tests/test_release.py`：发布清单与磁盘哈希一致性、许可文件、版本号一致、清单可复现。不需要 torch。
- `tests/test_cli_contract.py`：批量切分、输出顺序、错误位置、`--explain`、`--version`。不装 torch 也能跑。
- `tests/test_runtime.py`：`list-models`、入口点、批量与单图分数一致性、`--explain` 不改变分数。需要 torch，未装时自动跳过；`models/` 存在时还会跑真实推理。

CI 在 `.github/workflows/ci.yml`：Python 3.11/3.12/3.13 上跑静态检查与无 torch 测试；向 `main` 推送时额外装 CPU 版 torch，验证命令行入口真的可用。

## 基础权重与历史实验归档

| ZIP | 内容 |
| --- | --- |
| `robustleaflab-core.zip` | 两版 CLI 共用的固定基线与 v0.1.0 基础权重 |
| `robustleaflab-backbone-experiments.zip` | ResNet18 和 ConvNeXt-Tiny 对照与续训权重 |
| `robustleaflab-early-source-experiments.zip` | 早疫公开来源替换实验权重 |
| `robustleaflab-expanded-data-experiments.zip` | 训练数据扩容对照权重 |
| `robustleaflab-network-experiments.zip` | 层级分类和相应对照权重 |
| `robustleaflab-experimental-heads.zip` | 分型、局部特征、健康判定、早疫复核和同批次配对等实验分类头 |

实验 ZIP 保留研究用检查点和目录对应关系。归档包含模型张量与必要参数。 [v0.1.0 历史发布](https://github.com/kancer588-debug/RobustLeafLab/releases/tag/v0.1.0)

## 许可与第三方依赖

源码以 MIT 许可发布，见 `LICENSE`。**注意**：DINOv2 预训练权重由 Meta 以 **CC BY-NC 4.0（非商用）** 授权，运行时下载、不随仓库分发；因此依赖它的 `dino-subtype`、`dino-health`、`v0.1.0`、`current` 不能用于商业用途。完整声明、固定版本与 SHA-256 见 `THIRD_PARTY_NOTICES.md`。

## 分版本发布清单

`release-manifest.json` 为 format 2：`releases` 数组里每个版本独立一条。`v0.1.0` 条登记 6 个 ZIP 资产（`assets`）；`v0.2.0` 条没有 ZIP，改由 `bundled` 登记随源码分发的 6 个方向头，并用 `requires` 声明它依赖 `robustleaflab-core.zip` 的基础权重。清单由 `tools/build_release_manifest.py` 从磁盘重算生成，可用 `--check` 在 CI 里防止漂移。
