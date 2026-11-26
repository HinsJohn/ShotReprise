# Wan Video Agent

用 DeepSeek Flash ReAct Agent 调度首帧生成、Wan 图生视频和成片评审。Qwen-Image-2.1 生成场景首帧，Wan2.2-TI2V-5B 加载 RL850 LoRA 生成视频。Agent 根据帧证据调整动作提示词、时长或首帧，并从复评后的版本中选片。

## 目录

| 目录 | 内容 |
| --- | --- |
| `agent/` | GIF 与双人 MP4 Agent、视检、帧证据、修订和批量工具 |
| `inference/` | 本地 Wan 推理入口，支持首帧、LoRA 和 24 fps 视频 |
| `configs/` | GIF 运行预设、RL850 训练记录 |
| `posttrain/` | 人脸加权 SFT、SDE-Flow-GRPO 和奖励实现 |
| `scripts/` | 使用预设启动 GIF Agent |
| `requirements/` | Wan 环境和 Qwen Python 依赖层 |

## 环境与模型

实测环境为 Linux、Python 3.10.8、PyTorch 2.6.0、CUDA 12.4 和一张 48 GB RTX 4090。Wan 基座和 Qwen-Image-2.1 本地模型目录实测分别约 33 GiB 和 31 GiB。给模型、环境和输出预留额外空间。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
git clone https://github.com/modelscope/DiffSynth-Studio.git DiffSynth-Studio
git -C DiffSynth-Studio checkout 3f5fa5286fa6d35b3b12a739b4dde5500b191e5d
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements/wan.txt
python -m pip install --no-deps --target .deps/qwen21 -r requirements/qwen-overlay.txt
hf download Wan-AI/Wan2.2-TI2V-5B --local-dir models/Wan2.2-TI2V-5B
hf download Qwen/Qwen-Image-2.1 --local-dir models/Qwen-Image-2.1
```

将 RL850 LoRA 放到 `adapters/wan2.2-ti2v-5b-rl850.safetensors`。编辑 [inference.json](configs/inference.json) 可指定自己的模型、依赖和权重路径。Qwen 的新版本 `transformers` 和 `diffusers` 在独立依赖目录中加载，Wan 继续使用主环境版本。

## 生成和修订 GIF

在启动前将自己的 `DEEPSEEK_API_KEY` 注入环境。Agent 调用 DeepSeek 时会发送本轮评审需要的参考图或 GIF 抽帧。使用可上传给该服务的素材。

```bash
python scripts/run_gif.py --preset batch \
  --reference ./input/character.png --people 1 \
  --opening "A seated fox faces the camera, with all paws visible." \
  --intent "The fox raises its right front paw once and then returns to its resting pose." \
  --initial-profile short --seed 42 --output runs/fox-gif
```

已有首帧时，将 `--reference` 和 `--opening` 换成 `--first-frame ./input/opening.png`。双人和三人可重复传入 `--reference`，按镜头里的左右顺序给图，并设定 `--people`。每次运行使用新的输出目录。打开 `trace.json` 可查看通过状态、引证帧、改动和最终选片。

| 预设 | 首帧与视频宽高 | Qwen 步数 | Wan 步数 |
| --- | --- | ---: | ---: |
| `batch` | 640 × 384 | 22 | 18 |
| `standard` | 832 × 480 | 28 | 24 |

视频源为 24 fps，GIF 导出为 512 像素宽、12 fps。短档和长档分别使用 49 和 81 帧视频，GIF 约 2 秒和 3.33 秒。角色数、原始动作要求和同条件检查点对比的锁定参数受 Agent 工具校验。默认允许一次 Wan 修订，若动作、画面或循环仍有偏差，会保留待复核状态。

已有一条已生成的 GIF 时，可用 `--resume-draft` 复评原片并生成候选。批量复评与双人 MP4 的配置见 [运行手册](docs/运行手册.md)。

## 评测

在固定的 40 个案例上，初版 7 条通过全部评审。对 33 条待复核 GIF 进行一轮 DeepSeek 自主修订和选片，23 条选中修订版，10 条保留原版。该轮同口径复评中，动作通过由 12/33 到 25/33，首尾通过由 5/33 到 8/33。更新后的 40 条中有 12 条通过全部评审，28 条待复核。这里的结果来自模型评审和帧检测，代表这批案例上的表现。

训练和权重血缘见 [训练记录](docs/训练记录.md)。底座依据 [Wan2.2 模型卡](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) 的 Apache 2.0 条款，Qwen 图像环节遵循 [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE)。
