# Mathes 单图三维场景重建

[Mathes 能做什么](#mathes-能做什么) · [Mathes 怎样工作](#mathes-怎样工作) · [运行环境与依赖](#运行环境与依赖) · [用 Codex 开始](#用-codex-开始) · [English](README.md)

## Mathes 能做什么

**Mathes 能从一张参考图稳定、准确地重建出可编辑的 Blender 三维场景。**

前沿编程智能体已经能搭建复杂的三维场景。我们在实验中发现，当智能体主要靠对比参考图和渲染图来判断重建质量时，容易遇到两个问题。一是感知幻觉，智能体会遗漏物体，或误判物体的几何形状和空间关系。二是低效迭代，智能体反复调整显眼的细节，却始终没能修正背后的三维结构错误。

Mathes 通过 3D 子智能体帮助主智能体调度专业的三维工具，再由 Evolving Advisor 从历次修改的效果中总结经验，指导下一轮优化。

**Mathes 支持全尺度单视图重建，从局部物品组合、完整的室内布局到大范围的户外场景。**

![Mathes 从单张图像重建局部物品组合、室内房间和户外场景](assets/teaser.webp)

## Mathes 怎样工作

主智能体规划重建过程，编写 Blender 代码。Mathes 通过两项设计，帮助它判断场景应该怎样搭建，以及下一步优先修复什么。

3D 子智能体为建模提供三维证据。 Perception 估计相机和场景布局，Creator 生成物体资产，Verifier 检查组装好的场景。每个子智能体都可以按任务选择标准化的三维工具（Tool Bricks），把它们组合成可执行的工具链（Brick Chain），运行并复核结果，再把关键证据交给主智能体。例如，Perception 可以结合三维点图和物体掩码，推断每件物体在空间中的位置。

Evolving Advisor 用修复经验指导迭代。 经验库记录每轮发现的问题、尝试的修复方法和实际效果。Advisor 据此提炼可复用的策略，估计不同方法的有效性，找出被忽略或反复未解决的问题，再对验证反馈排序，向主智能体推荐最有希望奏效的修复方法。

## 运行环境与依赖

### 硬件

本地感知使用支持 CUDA 的 NVIDIA 显卡。我们的参考配置是 24 GB 显存的 GeForce RTX 3090。选用云端三维生成服务，可以把本地显存留给感知模型。

### 软件

安装 Git、Python 3.10 或更高版本和 Blender。我们的参考环境是 Windows 和 Blender 5.2。Mathes 可以安装支持 CUDA 的 PyTorch，也可以复用已有环境。

### 智能体与服务

1. 主智能体。 使用[包含 Codex 的 ChatGPT 订阅](https://help.openai.com/en/articles/11369540-using-codex-with-your-chatgpt-plan)登录 Codex。
2. 3D 子智能体。 接入视觉语言模型（VLM）API。如果使用 OpenAI，请为子智能体单独配置 [API 密钥](https://developers.openai.com/codex/auth)。
3. 图像生成。 接入支持生图和编辑的 API，例如混元图像（Hunyuan Image）。
4. 三维生成。 在本地运行 TRELLIS，或接入 Hunyuan3D 等云端 API。

### 三维模型权重

子智能体可以从你启用的工具中选择合适的组合。已有的权重可以直接复用，其余按需下载。

- 几何与位姿。 [MoGe-2 ViT-S](https://huggingface.co/microsoft/moge-2-vits-normal)、[Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small/tree/main)、[Depth Anything 3 Small](https://huggingface.co/depth-anything/DA3-SMALL)、[VGGT](https://huggingface.co/facebook/VGGT-1B) 和 [SAM 3D Objects](https://huggingface.co/facebook/sam-3d-objects)。
- 检测与分割。 [Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny)、[YOLO-World v2](https://docs.ultralytics.com/models/yolo-world)、[SAM 2.1 Hiera Tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny/blob/main/sam2.1_hiera_tiny.pt) 和 [SAM 3](https://huggingface.co/facebook/sam3)。
- 本地三维生成。 [TRELLIS.2](https://huggingface.co/ilintar/trellis2-gguf/tree/main/q8) 搭配 [trellis.cpp](https://github.com/pwilkin/trellis.cpp/releases/tag/v0.8.1)，或使用 [TRELLIS](https://huggingface.co/microsoft/TRELLIS-image-large)、[TripoSR](https://huggingface.co/stabilityai/TripoSR)。
- 可选的资产拆分。 [GeoSAM2](https://huggingface.co/VAST-AI/GeoSAM2) 搭配 SAM 2.1。

最快上手。 用 VLM 检测物体、用云端 API 生成三维资产时，只需下载 MoGe-2 ViT-S 和 SAM 2.1 Hiera Tiny 两份权重，合计约 300 MB。需要额外的表面掩码和局部掩码修补时，再加装 SAM 3。

## 用 Codex 开始

1. [下载 Mathes](https://github.com/adamcwan/mathes/archive/refs/heads/main.zip) 并解压，或运行 `git clone https://github.com/adamcwan/mathes.git`。
2. 在 Codex 中打开项目目录，准备好模型路径和服务所需的环境变量。
3. 新开一个对话，请 Codex 完成部署。

> 按 DEPLOYMENT.md 部署 Mathes，复用我已有的模型和服务，完成本地检查。

部署完成后重启 Codex，重新打开项目。模型路径、API 设置和终端命令详见[部署指南](DEPLOYMENT.md)。

## 第一次重建

在新对话中附上一张参考图，发送下面这句话。

> 用 Mathes 重建这张图中的场景。

Codex 会自动估计相机和空间布局，生成资产并在 Blender 中组装场景。随后，它会检查三维结构，对照参考图和渲染结果修正场景。完成后，你会得到一个可编辑的 `.blend` 文件和一张与参考图视角一致的渲染图。

## 许可证

Mathes 采用 [MIT 许可证](LICENSE)。

## 引用

如果 Mathes 对你的研究有帮助，欢迎引用我们的论文。

```bibtex
@misc{wan2026mathesmultiagenttoolharness,
  title={Mathes: Multi-Agent Tool Harness Framework with Evolving Strategies for
         Agentic Single-view 3D Reconstruction},
  author={Cheng Wan and Yongsen Mao and Zhiyang Dou and Haiping Wang and
          Yiheng Zhang and Guanghui Ma and Minhua Xu and Yuanzhi Gan and
          Yuan Liu and Wenping Wang},
  year={2026},
  eprint={2612.10899},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.10899},
}
```
