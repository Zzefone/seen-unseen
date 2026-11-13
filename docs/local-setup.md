# 本地环境配置（Windows 11 笔记本）

硬件：RTX 3060 Laptop 6 GB。用于正式训练、评估、摄像头测试和演示。云端环境见 `cloud-setup.md`。

## 1. Python 环境

用已有的 conda 环境 `tf`（`D:\anaconda3\envs\tf\python.exe`，Python 3.11），不新建环境。

```powershell
D:\anaconda3\Scripts\activate tf
python --version          # 应该是 3.11.x
```

## 2. PyTorch（待用户决定）

`tf` 里目前没有 PyTorch。两个选择，**装之前先和助手确认用哪个**：

| | 往 `tf` 装 CUDA 版 PyTorch | 用 base 环境 |
|---|---|---|
| 做法 | 下面的命令，约 3 GB，装在 D 盘 | base 已有 torch 2.6.0+cu118 |
| 问题 | 下载量大 | base 里 numpy、pandas 等有版本冲突，可能要修 |
| 建议 | 推荐，环境干净 | 只在不想下载时用 |

```powershell
nvidia-smi                # 右上角 "CUDA Version" 要 >= 12.1
pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu121
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

最后一行要打印出 `True` 和 `NVIDIA GeForce RTX 3060 Laptop GPU`。

## 3. 其他包

```powershell
cd <项目目录>
pip install --no-cache-dir -r requirements.txt
python -c "import ultralytics, cv2, pandas; print(ultralytics.__version__, cv2.__version__, pandas.__version__)"
```

`requirements.txt` 的注释里写着云端实测过的版本号。本地装完后，把实际版本记到 `docs/experiments.md` 第一条本地实验的"环境"一栏。

## 4. 缓存放到 D 盘

C 盘快满了。HuggingFace、Torch、Ultralytics 的缓存都放在项目目录的 `.cache/` 下（已在 `.gitignore` 里）。每次打开终端先设：

```powershell
$env:HF_HOME = "$PWD\.cache\huggingface"
$env:TORCH_HOME = "$PWD\.cache\torch"
$env:YOLO_CONFIG_DIR = "$PWD\.cache\ultralytics"
```

想一劳永逸，可以用 `conda env config vars set HF_HOME=D:\...\seen-unseen\.cache\huggingface`（三个变量都设），之后重新激活 `tf` 生效。

pip 装大包时加 `--no-cache-dir`。

## 5. 中文路径

Windows 用户目录的路径含中文，OpenCV 在 Windows 上读写不了含中文的路径。

- 项目放在 D 盘的纯英文路径下，数据、输出都在项目目录里。
- 代码里读写图片用 `cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)` 和 `cv2.imencode(".jpg", img)[1].tofile(path)`，不直接用 `cv2.imread` / `cv2.imwrite`。

## 6. 训练前检查

- 笔记本插电，Windows 电源模式选"最佳性能"（用电池时 GPU 会降频）。
- 第一次训练先用 `epochs=1` 和几十张图跑通，再开正式实验。
- 显存不够（CUDA out of memory）就把 `batch` 减半，或用 `batch=-1` 让 Ultralytics 自动选。
