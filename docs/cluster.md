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

## 2. SLURM 用法要点（2026-12-27 检查过模板）

- **从仓库根目录提交**，提交前先 `mkdir -p logs`。日志目录不存在时作业会直接失败，而且不留任何输出。作业在 `$SLURM_SUBMIT_DIR` 里运行，因为 SLURM 会把脚本复制到别处执行，不能按脚本所在位置找路径。
- **Python 环境**：批处理作业不读 `~/.bashrc`。所有模板都会先执行 `source cluster/slurm/env.sh`：默认自动激活 `.venv`；用 module 或 conda 的话，改 `env.sh` 里对应的那几行。
- **分区、账号、GPU 写法**：很多集群必须指定分区和账号。模板里的 `##SBATCH --partition` 和 `##SBATCH --account` 两行默认不生效，删掉一个 `#` 再填值。GPU 的写法也因集群而异：`--gres=gpu:1`、`--gpus=1`，或者带型号的 `--gres=gpu:<型号>:1`。
- **计算节点不能上网时**：
  - 数据（`pipeline.sh data`）在登录节点或数据传输节点上跑。约 2.5 小时，用 `tmux` 或 `nohup` 挂着，免得断线后中断。先看集群规定是否允许在登录节点跑长任务。
  - 预训练权重 `data` 步骤会自动先下载，也可以单独跑 `bash cluster/pipeline.sh prefetch`。之后训练完全不需要联网（Ultralytics 8.4 已在云端核实过）。
- **存储**：home 目录配额通常很小，仓库最好 clone 到 scratch 或 work 盘。
- **内存**：数据作业实测峰值 5.9 GB（Objects365 选图），模板申请 16G。

## 3. 数据（需要联网，不需要 GPU）

```bash
mkdir -p logs
bash cluster/pipeline.sh data          # 直接跑（登录节点上用 tmux / nohup）
sbatch cluster/slurm/data.sbatch       # 或者提交作业（计算节点能上网时）
```

依次做的事（每一步都能重跑，已经做完的部分会跳过）：

| 步骤 | 脚本 | 云端实测 |
|---|---|---|
| 预下载权重 | `pipeline.sh prefetch` | 几秒（YOLO26 和 YOLO11 的 n、s，共约 50 MB） |
| Open Images 选图 | `scripts/oi_build.py select` | 67～102 秒，峰值内存 1.1 GB；第一次会先下载约 5 GB 标注 CSV（云端约 3 分钟） |
| Open Images 下载图片 | `scripts/oi_build.py download` | 9,771 张；冒烟测试 96 张约 1 秒，完整下载没测过 |
| Objects365 选图 | `scripts/o365_build.py select` | 55～105 秒，峰值内存 5.9 GB；第一次会先下载约 1.6 GB 标注 |
| Objects365 抽图 | `scripts/o365_build.py extract --patches 0-50` | 每个压缩包约 2.5 分钟，50 个约 2 小时，共 8,688 张 |
| 合并 | `scripts/build_dataset.py` | 几秒 |
| T3 选图 | `scripts/t3_build.py select` | 约 1 分钟（只读 val + test 的标注，约 250 MB，Open Images 选图时已下载） |
| T3 下载图片 | `scripts/t3_build.py download` | 约 6,900 张、约 1.1 GB；冒烟测试 120 张约 2 秒 |

Objects365 抽图最慢，可以用作业数组并行：

```bash
python3 scripts/o365_build.py select
sbatch --array=0-50%4 cluster/slurm/o365_extract_array.sbatch   # 每个压缩包一个任务，最多同时 4 个
python3 scripts/o365_build.py status                            # 看进度；没完成的包重新提交同一条命令即可
python3 scripts/build_dataset.py                                # 全部完成后合并
```

数组里的 47 号任务会直接结束（镜像里没有 patch47）。

做完后 `python3 scripts/oi_build.py status` 和 `python3 scripts/o365_build.py status` 应该接近全部完成。少数图下载失败是正常的（S3 上已删除的图），记下数量即可。

**抽查标签**（每类看十几张，确认框是对的）：

```bash
python3 scripts/show_labels.py data/objects365/images --cls key --n 16 --out results/samples/key.jpg
python3 scripts/show_labels.py data/openimages/images --cls glasses --n 16 --out results/samples/glasses.jpg
```

## 3.5 训练（需要 GPU，数据准备好后可以离线）

```bash
python3 scripts/train.py --list                       # 实验列表
sbatch cluster/slurm/train.sbatch E1                  # 提交一个实验
sbatch cluster/slurm/train.sbatch E2 --batch 32       # 实验编号后面可以跟 train.py 的参数，会覆盖默认值
bash cluster/pipeline.sh train E1 --device 0          # 不用 SLURM，直接跑
```

- 先跑 E1，记下每轮耗时，再决定其他实验的轮数。E1 没问题后，E2～E4 可以同时提交，它们互不影响（训练步骤不会改写图片清单）。
- 数据作业跑完自动开始训练：`sbatch --dependency=afterok:<数据作业号> cluster/slurm/train.sbatch E1`。
- 默认 YOLO26（`--family yolo11` 换成 YOLO11）、100 轮、imgsz 640、batch 16、早停 30 轮。显存大可以用 `--batch 32` 或 `--batch -1`（自动）。
- 超出作业时限被停掉的话，接着跑：`sbatch cluster/slurm/train.sbatch E1 --resume`。
- 输出在 `runs/<实验>/`，每次训练结束会在 `results/train_summary.csv` 追加一行。

## 3.6 评测（需要 GPU，可以离线；云端用冒烟权重在 CPU 上跑通过，2026-12-27）

```bash
sbatch cluster/slurm/eval.sbatch runs/E1/weights/best.pt              # 提交作业
bash cluster/pipeline.sh eval runs/E1/weights/best.pt --device 0      # 不用 SLURM，直接跑
```

等价于下面两步（可以单独跑）：

```bash
python3 scripts/evaluate.py runs/E1/weights/best.pt --device 0   # 阈值（val）、T1、T3、unknown
python3 scripts/audit.py export runs/E1/weights/best.pt          # 人工核验用的拼图和 CSV
```

- 先要跑完 `pipeline.sh data`（包括 T3 的图）；评测步骤不会改写图片清单，可以和训练、其他评测同时跑。
- `evaluate.py` 先在 val 上定置信度阈值 τ（14 类平均 F1 最大）和 unknown 阈值，再出 T1（两个来源分别和合并，另跑一遍 Ultralytics 自带的 val 作参照）、T3、unknown。`--parts val t1` 只跑一部分；`--no-ultralytics` 跳过参照。
- 预测结果缓存在 `runs/eval/<实验>/`，权重不变就不重复预测。输入尺寸默认用训练时的 imgsz。
- 输出在 `results/eval/<实验>/`，都是小文件（CSV、JSON、PNG，`audit/` 里的拼图约 1 MB）。
- 没有 `data/t3/` 时只跑阈值和 T1。

## 4. 结果怎么交回来

训练完把这些小文件提交到仓库（或者发给助手）：

- `results/train_summary.csv`
- `runs/<实验>/results.csv`、`runs/<实验>/args.yaml`，以及 `runs/<实验>/` 下的图（`results.png`、`confusion_matrix*.png`、`*_curve.png`），复制到 `results/runs/<实验>/`
- 权重 `runs/<实验>/weights/best.pt`（约 5～20 MB）不进仓库，留在集群上，演示时拷到笔记本
- 节点信息：GPU 型号、每轮耗时
- 评测结果：整个 `results/eval/<实验>/` 文件夹（含 `audit/` 里的拼图和 `audit.csv`，核验列由助手看图填）

助手根据这些结果做分析、画图、写实验记录。
