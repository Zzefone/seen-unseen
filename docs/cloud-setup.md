# 云端环境配置

云端会话（Claude Code on the web）在 Anthropic 的服务器上跑，电脑关机也能用。在手机 Claude App 的 Code 标签或 claude.ai/code 里开新会话、发指令。

## 一次性配置（用户在网页或手机上操作）

1. 在 GitHub 账号 `Zzefone` 下建私有仓库 `seen-unseen`，空仓库，不要勾选 README、.gitignore 或许可证。本地再推送初始版本。
2. 打开 claude.ai/code，连接 GitHub，给 `seen-unseen` 装上 Claude GitHub App。
3. 新建一个云端环境，或者编辑 Default 环境：
   - **Network access** 选 **Limited**，勾选 **Allow package managers**。
   - **Allowed domains** 填下面几行：

     ```
     download.pytorch.org
     huggingface.co
     *.huggingface.co
     *.hf.co
     openaipublic.azureedge.net
     ```

     默认名单已经包含 PyPI、GitHub、`storage.googleapis.com` 和 `*.amazonaws.com`，Open Images 的标注和图片就在后两处。上面这几行分别给 CPU 版 PyTorch、HuggingFace 模型（Grounding DINO）和 CLIP 权重（YOLO-World）用。
   - **Setup script** 粘贴 `cloud/setup.sh` 的全部内容。脚本在 5 分钟内跑完，环境就会被缓存，之后新会话不用重装。
4. 开新会话：选仓库 `seen-unseen` 和上面的环境。

## 第一次会话先检查

- `python3 -c "import torch, ultralytics, transformers; print(torch.__version__, ultralytics.__version__)"` 能打印出版本号
- 能访问 Open Images：`curl -sI https://storage.googleapis.com/openimages/v5/class-descriptions-boxable.csv`
- 能访问 HuggingFace：`curl -sI https://huggingface.co`

`cloud/setup.sh` 还没在云端实测过。如果安装失败，让 Claude 修好脚本并提交，再把新内容粘回环境设置。

## 云端的限制（2026-11 官方文档）

- 4 vCPU、16 GB 内存、30 GB 磁盘，没有 GPU
- 前台命令最长 10 分钟；超时后转到后台，再跑约 30 分钟会被停（可以用环境变量 `BASH_DEFAULT_TIMEOUT_MS` 调长）
- 会话空闲几分钟后机器会暂停，之后可能被回收；回收后对话还在，后台任务会停，没提交的文件不保证还在
- 每个新会话都从仓库重新克隆，数据集要重新下载
- 和本地会话共用订阅用量，不另外收费

## 平时怎么用

- 出门在外：手机上开云端会话，说清楚要做什么，比如"写 Open Images 下载和转换脚本，用 50 张图跑通"。Claude 做完会提交推送。
- 回到电脑前：本地 `git pull`，用笔记本的 GPU 跑正式训练和演示。
