# 在集群上跑数据下载和训练

数据下载（约 10 GB、约 2.5 小时）和正式训练都放到集群上跑。云端会话只写代码和做小规模测试；本地笔记本留给摄像头测试和演示。

所有脚本都在云端测试过（2026-12-21）：用一小部分数据（Open Images 96 张、Objects365 1 个压缩包 150 张）在 CPU 上把选图、下载、合并、训练 1 轮全部跑通。完整数据和 GPU 训练还没在集群上跑过。

## 0. 需要用户先确认的集群信息

- 作业系统：是不是 SLURM（`cluster/slurm/` 里的脚本按 SLURM 写，是模板，分区和账号要改）
- GPU 型号和显存
- 计算节点能不能上网。不能的话，数据下载在登录节点或数据传输节点上跑，训练再提交到 GPU 节点
- 存储配额：至少留 15 GB（数据约 10 GB，加训练输出）

## 1. 环境

```bash
git clone <仓库地址> seen-unseen && cd seen-unseen
git checkout claude/hopeful-ptolemy-rp1ulv        # 合并到 main 之后改成 main
python3 -m venv .venv && source .venv/bin/activate   # 或者用集群的 conda / module
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # 按集群的 CUDA 版本选
pip install -r requirements.txt
python -c "import torch, ultralytics; print(torch.__version__, torch.cuda.is_available(), ultralytics.__version__)"
```

服务器没有显示器，`opencv-python` 装不上或者 import 报 libGL 错误时，换成 `opencv-python-headless`。

## 2. 数据（需要联网，不需要 GPU）

```bash
bash cluster/pipeline.sh data
```

依次做的事（每一步都能重跑，做完的部分会跳过）：

| 步骤 | 脚本 | 云端实测 |
|---|---|---|
| Open Images 选图 | `scripts/oi_build.py select` | 67 秒；先下载约 5 GB 标注 CSV（云端约 3 分钟） |
| Open Images 下载图片 | `scripts/oi_build.py download` | 9,771 张；冒烟测试 96 张用了约 1 秒，完整下载没测过 |
| Objects365 选图 | `scripts/o365_build.py select` | 55 秒；先下载约 1.6 GB 标注 |
| Objects365 抽图 | `scripts/o365_build.py extract --patches 0-50` | 每个压缩包约 2.5 分钟，50 个约 2 小时，8,688 张 |
| 合并 | `scripts/build_dataset.py` | 几秒 |

Objects365 抽图最慢。SLURM 上可以并行：

```bash
mkdir -p logs
python3 scripts/o365_build.py select
sbatch --array=0-50%8 cluster/slurm/o365_extract_array.sbatch   # 最多同时 8 个
python3 scripts/o365_build.py status                            # 看进度
```

做完后 `python3 scripts/oi_build.py status` 和 `python3 scripts/o365_build.py status` 应该接近全部完成。少数图下载失败（S3 上被删的图）是正常的，记下数量。

**抽查标签**（每类看十几张，确认框是对的）：

```bash
python3 scripts/show_labels.py data/objects365/images --cls key --n 16 --out results/samples/key.jpg
python3 scripts/show_labels.py data/openimages/images --cls glasses --n 16 --out results/samples/glasses.jpg
```

## 3. 训练（需要 GPU）

```bash
python3 scripts/train.py --list                 # 实验列表
bash cluster/pipeline.sh train E1 --device 0    # 直接跑
sbatch cluster/slurm/train.sbatch E1            # 或者提交作业
```

- 核心实验 E1～E4 先跑 E1，记下每轮耗时，再决定其他实验的轮数。
- 默认 YOLO26（`--family yolo11` 换成 YOLO11）、100 轮、imgsz 640、batch 16、早停 30 轮。显存大可以 `--batch 32` 或 `--batch -1`（自动）。
- 中断了用 `python3 scripts/train.py E1 --resume` 接着跑。
- 输出在 `runs/<实验>/`，每次训练结束会在 `results/train_summary.csv` 追加一行。

## 4. 结果怎么交回来

训练完把这些小文件提交到仓库（或者发给助手）：

- `results/train_summary.csv`
- `runs/<实验>/results.csv`、`runs/<实验>/args.yaml`，以及 `runs/<实验>/` 下的图（`results.png`、`confusion_matrix*.png`、`*_curve.png`），复制到 `results/runs/<实验>/`
- 权重 `runs/<实验>/weights/best.pt`（约 5～20 MB）不进仓库，留在集群上，演示时拷到笔记本
- 节点信息：GPU 型号、每轮耗时

助手根据这些结果做分析、画图、写实验记录。
