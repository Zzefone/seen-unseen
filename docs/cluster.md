# 在集群上跑数据下载和训练

数据下载（约 10 GB、约 2.5 小时）和正式训练都放到集群上跑。云端会话只写代码和做小规模测试；本地笔记本留给摄像头测试和演示。

所有脚本都在云端测试过（2026-12-21）：用一小部分数据（Open Images 96 张、Objects365 1 个压缩包 150 张）在 CPU 上把选图、下载、合并、训练 1 轮全部跑通。完整数据和 GPU 训练还没在集群上跑过。

## 0. 先确认能不能用 Albator 跑这个项目（必须先做）

集群是学校的 Albator（Télécom SudParis 教学集群，SLURM，只有 `preemptable` 分区）。它的使用规则第 4 条：**集群上运行的程序必须由人编写**，作业里用了生成式 AI 要符合该练习的要求并如实说明；任何 AI agent 都不能接触集群。2026-12-04 老师 Marius Preda 书面同意的是 **PickWise 第 6 项**，许可只针对那个项目。

这个项目的代码基本由 AI 写，所以在 Albator 上跑之前要先拿到书面许可（向本课老师 Decky Aspandi 和/或 Albator 管理员，按 PickWise 那次的做法），问清：

- 能否用 Albator 跑这门课（HTI Artificial Intelligence）的期末项目，用哪个账号（`ima_7216` 还是 `pro_7235`，还是要新开）
- AI 写的代码能否在上面跑（job 由你手动提交，AI 不接触集群）
- 要不要 `--comment` 注明课程、任务名有没有规定前缀、GPU 时数上限

拿到许可前不要提交。模板里先填了 `ima_7216`，`--comment` 留了占位行。

助手不登录集群，所有命令都由你手动运行。

## 1. 环境（Albator：没有 conda 和 module，用 uv）

在登录节点上做（每人只有 4 GiB 内存，`/tmp` 是内存盘也算在里面，所以缓存都放 home）：

```bash
git clone <仓库地址> ~/seen-unseen && cd ~/seen-unseen
git checkout claude/hopeful-ptolemy-rp1ulv        # 合并到 main 之后改成 main
export UV_CACHE_DIR=$HOME/.cache/uv-seen UV_CONCURRENT_DOWNLOADS=8 UV_CONCURRENT_INSTALLS=4
uv venv --python 3.12 ~/venvs/seen && source ~/venvs/seen/bin/activate
nohup uv pip install -r requirements.txt > ~/seen-setup.out 2>&1 &   # 从 PyPI 装，Linux 版 torch 自带 CUDA 13，驱动支持
tail -n 5 ~/seen-setup.out                                             # 装完再往下
```

- `requirements.txt` 里是 `opencv-python`；服务器上 import 报 libGL 错误时换成 `opencv-python-headless`。
- 不要加 `--torch-backend` 或 PyTorch 官方源，直接用 PyPI（PickWise 那次加了反而装不上）。
- GPU 检查放进作业里做，登录节点没有 GPU：`srun -A ima_7216 -p preemptable -q preemptable --gres=gpu:nvidia_l4:1 --time=00:10:00 --mem=8G bash -c 'source ~/venvs/seen/bin/activate; python -c "import torch, ultralytics; print(torch.__version__, torch.cuda.is_available(), ultralytics.__version__)"'`
- 作业里的环境由 `cluster/slurm/env.sh` 激活，默认就是 `~/venvs/seen`（别的位置设 `SEEN_VENV`）。

## 2. SLURM 用法要点（按 Albator 说明改过，2026-12-27）

- **从仓库根目录提交**，提交前先 `mkdir -p logs`（日志目录不存在作业会直接失败，不留输出）。
- **账号、分区、QoS 已写进模板**：`--account=ima_7216 --partition=preemptable --qos=preemptable`。提交前先 `sbatch --test-only cluster/slurm/train.sbatch E1` 看能不能被接受。
- **GPU**：要写型号。模板默认 `--gres=gpu:nvidia_l4:1`（L4 24 GB，对这个项目够用）。H100、H200 在 fairshare 里按 L4 的 14 倍计，没必要用。
- **登录节点不跑任何数据或训练步骤**：选图峰值 5.9 GB，超过 4 GiB 会被直接杀。数据也用 `sbatch` 跑；Albator 的计算节点能上网。
- **抢占**：preemptable 的作业随时可能被直接杀掉（开始后前 5 分钟不会），然后自动重新排队，最多 5 次。所以：
  - 模板都加了 `--requeue`，日志用 `--open-mode=append`，重排后接着写同一个日志；
  - 每一步都能从中断处接着做：图片和标签先写临时文件再改名；训练检测到 `runs/<实验>/weights/last.pt` 就自动续训，并且每轮额外存一份原子写入的 `last_good.pt`，防止 `last.pt` 写到一半被杀；
  - 第 6 次被抢后作业会挂起（`squeue` 里显示 held）。`scancel` 掉，再提交同一条命令，会接着跑。
- **看进度**：不要用 `tail -f` 看计算节点写的日志（可能一直不刷新）。用 `squeue -u $USER`、`sacct -j <作业号>`，日志用 `tail -n 30 logs/<文件>` 每次重新读。
- **资源**：数据作业实测峰值 5.9 GB，申请 12G；训练先申请 24G，E1 跑完用 `sacct -j <作业号> --format=MaxRSS` 看实际用量再调小（规则要求按实际需要申请）。
- **存储**：都放 home（NFS），数据约 10 GB，加训练输出约 15 GB；个人配额查不到，用完的大文件及时删。
- **先小规模测试**（规则第 7、8 条）：第一次先交冒烟测试，见第 3 节开头。

## 3. 数据（需要联网，不需要 GPU）

先交一个冒烟测试，确认环境、账号、GPU、下载都没问题：

```bash
mkdir -p logs
sbatch --test-only cluster/slurm/smoke.sbatch   # 只检查账号、分区、GPU 写法能不能被接受
sbatch cluster/slurm/smoke.sbatch
```

它会做完整的选图（选图结果是正式的，后面 `data` 接着用），但只下少量图片（Open Images 每个划分 30 张、Objects365 1 个压缩包、T3 每组 20 张），在 GPU 上训练 1 轮，再跑一遍评测。云端用 CPU 跑完约 3.5 分钟（标注已下载）；集群上第一次要先下载约 7 GB 标注，预计多十几分钟。日志最后一行是 `smoke test passed` 就算通过。冒烟的分数没有意义，`results/eval/E1_smoke/` 不要提交。

冒烟测试通过后跑完整数据（约 2.5 小时，不需要 GPU）：

```bash
sbatch cluster/slurm/data.sbatch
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
sbatch --wrap "source cluster/slurm/env.sh && python3 scripts/o365_build.py select" -A ima_7216 -p preemptable -q preemptable --mem=12G --time=00:30:00 -J ia-seen-o365sel -o logs/%x-%j.out
sbatch --array=0-50%4 cluster/slurm/o365_extract_array.sbatch   # 选图完成后：每个压缩包一个任务，最多同时 4 个
python3 scripts/o365_build.py status                            # 看进度（只读，登录节点可以跑）；没完成的包重新提交同一条命令即可
sbatch --wrap "source cluster/slurm/env.sh && python3 scripts/build_dataset.py" -A ima_7216 -p preemptable -q preemptable --mem=4G --time=00:15:00 -J ia-seen-build -o logs/%x-%j.out   # 全部完成后合并
```

数组里的 47 号任务会直接结束（镜像里没有 patch47）。

做完后 `python3 scripts/oi_build.py status` 和 `python3 scripts/o365_build.py status` 应该接近全部完成。少数图下载失败是正常的（S3 上已删除的图），记下数量即可。

**抽查标签**（每类看十几张，确认框是对的）：

```bash
python3 scripts/show_labels.py data/objects365/images --cls key --n 16 --out results/samples/key.jpg
python3 scripts/show_labels.py data/openimages/images --cls glasses --n 16 --out results/samples/glasses.jpg
```

（只画 16 张图，内存很小，登录节点上可以跑。）

## 3.5 训练（需要 GPU，数据准备好后可以离线）

```bash
python3 scripts/train.py --list                       # 实验列表
sbatch -J ia-seen-E1 cluster/slurm/train.sbatch E1              # 提交一个实验（-J 让任务名带上实验号）
sbatch -J ia-seen-E2 cluster/slurm/train.sbatch E2 --batch 32   # 实验编号后面可以跟 train.py 的参数，会覆盖默认值
```

- 先跑 E1，记下每轮耗时，再决定其他实验的轮数。E1 没问题后，E2～E4 可以同时提交，它们互不影响（训练步骤不会改写图片清单）。
- 数据作业跑完自动开始训练：`sbatch --dependency=afterok:<数据作业号> cluster/slurm/train.sbatch E1`。
- 默认 YOLO26（`--family yolo11` 换成 YOLO11）、100 轮、imgsz 640、batch 16、早停 30 轮。显存大可以用 `--batch 32` 或 `--batch -1`（自动）。
- 被抢占会自动续训；超出作业时限（12 小时）被停掉的话，再交一次同一条命令就接着跑（不用加 `--resume`）。
- 训练完会留下 `runs/<实验>/DONE`，再交同一条命令会直接结束；要重新训练就删掉 `runs/<实验>/`。
- 输出在 `runs/<实验>/`，训练完会在 `results/train_summary.csv` 追加一行（最佳轮的 val 指标、总训练小时数）。
- GPU 时数：先看 E1 实际用了多少小时，再决定其他实验的轮数和要不要都跑（老师给 PickWise 的额度是 20–40 GPU 时，这个项目的额度要问）。

## 3.6 评测（需要 GPU，可以离线；云端用冒烟权重在 CPU 上跑通过，2026-12-27）

```bash
sbatch -J ia-seen-eval-E1 cluster/slurm/eval.sbatch runs/E1/weights/best.pt   # 提交作业
```

等价于下面两步（要单独跑也放进作业，不要在登录节点上跑）：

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
