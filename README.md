<h1 align="center">Wan Video Agent</h1>

<p align="center"><strong>从角色参考图到可评审、可自动修订的动态 GIF</strong></p>

<p align="center">
  <a href="#效果展示">效果展示</a> ·
  <a href="#自动修订">修订对比</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="https://huggingface.co/Hins763/wan2.2-ti2v-5b-rl850-lora">Hugging Face · RL850 LoRA ↗</a>
</p>

用 **Qwen-Image-2.1** 根据参考图生成首帧，用 **Wan2.2-TI2V-5B + RL850 LoRA** 生成视频，再由 **DeepSeek Flash ReAct Agent** 检查角色、动作、画面和首尾。Agent 可引用具体帧来决定如何修改，并从原版和修订版中选片。

## 效果展示

| 双人互动 · 秋日好友 | 人物特写 · 夜间工作 | 动物微动作 · 林间红狐 |
| :---: | :---: | :---: |
| ![秋日中两人相视微笑](docs/media/autumn-friends.gif) | ![一位黑人男性侧身敲击笔记本键盘](docs/media/night-laptop.gif) | ![林间红狐竖起耳朵并轻转头](docs/media/woodland-fox.gif) |
| 左侧人物转头，与右侧人物相视一笑。 | 低光侧脸，手指轻敲键盘，镜头固定。 | 耳朵和鼻尖轻动，毛色与环境稳定。 |

这里展示的是使用 RL850 LoRA 的端到端生成样例，三个片段均通过本项目的四项模型评审。

## 自动修订

同一只钩织熊、同一首帧和种子。原版里熊的整个身体转动，点头不清楚。DeepSeek 引用第 0、16、23 帧，决定保留首帧，改写提示词，让身体保持原位，只有头部完成低头和回正。复评后它选了新版。

| 修订前 · 身体转动，点头未完成 | 修订后 · 头部下倾并回正 |
| :---: | :---: |
| ![钩织熊修订前](docs/media/crochet-bear-before.gif) | ![钩织熊修订后](docs/media/crochet-bear-revised.gif) |
| 动作和首尾衔接未通过 | 动作、首尾衔接、形象及画面均通过复评 |

```mermaid
flowchart LR
    A[参考图与动作说明] --> B[Qwen 生成首帧]
    B --> C[Wan + RL850 生成 GIF]
    C --> D[DeepSeek 按帧复评]
    D --> E[选中原版或修订版]
    D -- 调整动作或时长 --> C
    D -- 重做首帧 --> B
```

## 评测

对原始 40 个案例中的 33 个待复核案例开展一轮修订。生成候选后，DeepSeek 选中 23 个修订版，保留 10 个原版。

| 33 个案例，同一轮模型复评 | 原版通过 | 最终选版通过 |
| --- | ---: | ---: |
| 动作完成度 | 12/33 | **25/33** |
| 首尾衔接 | 5/33 | **8/33** |

40 个案例的全项通过数由 **7 提升到 12**。这组数字反映整条 Agent 流程在这批案例上的表现。首尾跳变、精细动作和多角色互相遮挡仍是常见难点。Wan 检查点的配对结果见 [Hugging Face 评测汇总](https://huggingface.co/Hins763/wan2.2-ti2v-5b-rl850-lora/blob/main/evaluation.json)。

## 快速开始

实测环境为 Linux、Python 3.10、PyTorch 2.6、CUDA 12.4 和一张 48 GB RTX 4090。Wan 与 Qwen 的本地基座目录实测合计约 64 GiB。

<details>
<summary>展开完整环境安装命令</summary>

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

Qwen 的依赖加载在独立目录中。可在 [推理配置](configs/inference.json) 中调整模型和依赖路径。

</details>

下载项目适配器和校验文件。私有预览期间，先用有该模型仓库访问权限的账号登录 Hugging Face CLI。

```bash
hf download Hins763/wan2.2-ti2v-5b-rl850-lora \
  wan2.2-ti2v-5b-rl850.safetensors SHA256SUMS.txt --local-dir adapters
(cd adapters && sha256sum -c SHA256SUMS.txt)
```

设置 `DEEPSEEK_API_KEY` 环境变量后，传入自己的参考图。Agent 评审会向 DeepSeek 发送本轮所需的参考图或抽帧。

```bash
python scripts/run_gif.py --preset batch \
  --reference ./input/character.png --people 1 \
  --opening "A seated fox faces the camera, with all paws visible." \
  --intent "The fox raises its right front paw once and returns to its resting pose." \
  --initial-profile short --seed 42 --output runs/fox-gif
```

已有首帧时，用 `--first-frame ./input/opening.png` 替换 `--reference` 和 `--opening`。多人按镜头左右顺序传入多个 `--reference`。输出目录里的 `trace.json` 记录了评审帧、改动和最终选片。

| 预设 | 分辨率 | Qwen 首帧步数 | Wan 视频步数 |
| --- | --- | ---: | ---: |
| `batch` | 640 × 384 | 22 | 18 |
| `standard` | 832 × 480 | 28 | 24 |

Wan 输出为 24 fps。短档和长档分别生成 49 帧与 81 帧视频，对应约 2 秒与 3.33 秒的 12 fps GIF。匹配检查点可在锁定参数下对比，已有 GIF 可用 `--resume-draft` 复评。

## 项目结构

- [Agent 与评审](agent/) 提供单人或多主体 GIF、双人 MP4、帧证据和 `revise_gif`。
- [Wan 推理](inference/) 提供独立的 I2V、LoRA 加载和 MP4 导出。
- [后训练](posttrain/) 包含人脸加权 SFT、SDE-Flow-GRPO 和质量奖励。
- [运行手册](docs/运行手册.md) 说明双人视频和批量复评，[训练记录](docs/训练记录.md) 说明权重血缘和训练设置。

<details>
<summary>展示素材来源与上游许可</summary>

| 展示 | 参考素材 |
| --- | --- |
| 秋日好友 | Julio Lopez · [Pexels](https://www.pexels.com/photo/two-friends-smiling-outdoors-in-autumn-29711471/) |
| 夜间工作 | Theo Decker · [Pexels](https://www.pexels.com/photo/man-typing-on-his-laptop-5955108/) |
| 林间红狐 | Rok Romih · [Pexels](https://www.pexels.com/photo/curious-red-fox-in-wild-nature-4382003/) |
| 钩织熊 | Nikita Nikitin · [Pexels](https://www.pexels.com/photo/close-up-of-handmade-toys-11007818/) |

展示文件为以这些素材为参考的生成 GIF。上游限制见 [Pexels License](https://www.pexels.com/license/)、[Wan2.2 模型卡](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) 和 [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE)。

</details>
