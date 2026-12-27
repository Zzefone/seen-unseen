# Seen & Unseen：AI 课程期末项目

HTI Artificial Intelligence（Telecom SudParis，Decky Aspandi）的期末 Applied AI Project。题目是目标检测：在 Open Images 公开数据上训练 YOLO，检测 COCO 80 类之外的日常物品；系统测试它碰到没见过的物体时会怎样，再用开放词汇检测补上这个短板。完整计划见 `docs/plan.md`。

## 沟通和交付

- 用中文和用户沟通。代码注释、README、PPT 和实验记录用英语（课程用英语授课）。
- 用户希望助手承担大部分工作：代码、实验、分析、图表、PPT 内容都由助手完成。需要用户本人做的事（录摄像头画面、拿实物测试、手机测试、上台演示），一次说清楚做什么、存到哪里、文件怎么命名。
- 实验结论必须有实际运行结果支撑，不编造指标、截图或成功运行。
- 课程硬性要求和助手的实现建议分开写；PDF 没写的信息标为未知，不猜老师的要求。
- 如果老师要求书面报告：在本地按 AI 课的可编辑 Word 模板（`D:\1_VAR_blog\AI\TP1_Report.docx`）写，云端做不了。

## 课程硬性要求

摘自 `Project_Definition_2026.pdf`（只在本地，不进仓库）：

- 训练和测试代码（PDF 里 "training" 前带星号，没有说明含义）
- 在自己电脑上演示；能在手机上跑可以加分
- 在方法、输入（传感）、输出（任务）上有改进
- 15 分钟展示 + 10 分钟问答
- 1.5 个月内能完成（PDF 日期 2026-11-10）
- 老师对目标检测的提示："demonstration, check with unseen object"

未知，待用户问老师：截止和答辩日期、个人还是小组、是否要书面报告、评分标准、提交方式、题目要不要报备、能否用预训练模型和 Ultralytics 这类现成库、"*training" 的星号是什么意思（决定 Faster R-CNN 是否必做）。

## 在哪里跑什么

| | 云端会话 | 本地笔记本 |
|---|---|---|
| 硬件 | 4 vCPU、16 GB 内存、30 GB 磁盘，没有 GPU | RTX 3060 Laptop 6 GB，Windows 11 |
| 适合 | 写代码、数据下载和转换脚本、小规模 CPU 冒烟测试（几十张图、1～2 轮）、开放词汇模型少量图片评估、文档、PPT 内容 | 正式训练和评估、摄像头测试、演示 |
| 限制 | 后台命令约 30 分钟会被停；会话空闲会暂停，机器可能被回收；每个新会话从仓库重新克隆 | |

- 用户有集群：学校的 Albator（SLURM，只有 preemptable 分区，GPU 有 L4/H100/H200，计算节点能上网；说明是用户 12-27 发来的）。完整数据下载和正式训练都在集群上跑，步骤见 `docs/cluster.md`。Albator 规定集群上的程序要由人编写、AI agent 不能接触集群；PickWise 拿到的许可只针对那个项目。这个项目要先拿到书面许可才能在上面跑（`docs/cluster.md` 第 0 节）。助手不登录集群，命令都由用户手动提交。本地笔记本留给摄像头测试和演示。
- 云端不做正式训练。长任务拆小，结果及时提交。环境配置见 `docs/cloud-setup.md`，本地见 `docs/local-setup.md`。
- 本地实验优先用 conda 环境 `tf`（`D:\anaconda3\envs\tf\python.exe`，Python 3.11），缺的包装进去，不新建环境。`tf` 目前没有 PyTorch。本地 GPU 训练前先问用户：往 `tf` 装 CUDA 版 PyTorch（约 3 GB），还是用 base 环境（已有 torch 2.6.0+cu118，但 base 里 numpy 和 pandas 等模块有版本冲突）。
- 本地大文件（数据集、权重、HuggingFace 和 Torch 缓存）都放在项目目录下（D 盘），不放快满的 C 盘：`HF_HOME`、`TORCH_HOME`、`YOLO_CONFIG_DIR` 指向项目内的 `.cache/`；pip 装大包加 `--no-cache-dir`。
- 本地 Windows 用户目录的路径含中文字符，而 Windows 下 OpenCV 不能读写含中文的路径：读写图片用 `cv2.imdecode` / `cv2.imencode` 配合 Python 文件读写，输出不要放到用户目录。
- 代码要同时能在 Linux（云端）和 Windows（本地）跑：用 `pathlib` 和相对路径，不写死盘符。

## 仓库约定

- 数据集、训练输出、模型权重、虚拟环境和缓存都不进仓库（见 `.gitignore`），要能用脚本一键重新下载或生成。
- `results/` 只放小文件：指标 CSV/JSON、图表、少量示例图。
- 每次实验在 `docs/experiments.md` 记一条：日期、在哪跑、命令、参数、结果、结论。
- 云端会话做完一项就提交并推送到当前会话的分支，需要合并到 `main` 时按用户的意思开 PR。结束时用中文简要说明做了什么、还差什么、需要用户做什么。
- 博客在另一个仓库（本地 `D:\1_VAR_blog\myblog`），只有用户明确要求时才更新，云端会话不处理。
