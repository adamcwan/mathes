<h1 align="center">
Mathes: Multi-Agent Tool Harness Framework<br>
with Evolving Strategies for<br>
Agentic Single-view 3D Reconstruction
</h1>

<p align="center">
<a href="https://openreview.net/profile?id=~Cheng_Wan1">Cheng Wan</a><sup>1</sup>,
<a href="https://sammaoys.github.io/">Yongsen Mao</a><sup>1</sup>,
<a href="https://frank-zy-dou.github.io/">Zhiyang Dou</a><sup>2</sup>,
<a href="https://hpwang-whu.github.io/">Haiping Wang</a><sup>1</sup>,
<a href="https://graphic-kiliani.github.io/homepage/">Yiheng Zhang</a><sup>1</sup><br>
<a href="https://openreview.net/profile?id=~Guanghui_Ma3">Guanghui Ma</a><sup>3</sup>,
<a href="https://openreview.net/profile?id=~Minhua_Xu1">Minhua Xu</a><sup>3</sup>,
<a href="https://openreview.net/profile?id=~Yuanzhi_Gan1">Yuanzhi Gan</a><sup>3</sup>,
<a href="https://liuyuan-pal.github.io/">Yuan Liu</a><sup>1,†</sup>,
<a href="https://scholar.google.com/citations?user=28shvv0AAAAJ">Wenping Wang</a><sup>4,†</sup>
</p>

<p align="center">
<sup>1</sup> The Hong Kong University of Science and Technology<br>
<sup>2</sup> Massachusetts Institute of Technology &nbsp; <sup>3</sup> Tencent &nbsp; <sup>4</sup> Texas A&amp;M University
</p>

<p align="center"><sup>†</sup> Corresponding authors</p>

<p align="center"><a href="https://arxiv.org/abs/2612.10899">arXiv</a> &nbsp; | &nbsp; <a href="https://adamcwan.github.io/mathes-page/">Project Page</a></p>

[What Mathes Does](#what-mathes-does) · [How Mathes Works](#how-mathes-works) · [Dependencies](#dependencies) · [Start with Codex](#start-with-codex) · [中文指南](README.zh-CN.md)

## What Mathes Does

**Mathes delivers stable, accurate 3D reconstruction from a single image, producing an editable Blender scene.**

Frontier coding agents can already build complex 3D scenes. We found two recurring problems when agents rely mainly on comparing rendered images with the reference. Perceptual hallucinations cause agents to miss objects or misjudge their geometry and spatial relationships. Ineffective refinement traps agents in loops where they repeatedly edit visible details while the underlying 3D errors persist.

Mathes gives coding agents access to specialized 3D tools through 3D subagents. An Evolving Advisor learns from the outcomes of past edits to guide the next round of reconstruction.

**Mathes reconstructs scenes at all scales, from close-up arrangements of objects to entire rooms and large outdoor environments.**

![Mathes reconstructs local arrangements, indoor rooms and outdoor environments from a single view.](assets/teaser.webp)

## How Mathes Works

The main coding agent plans the reconstruction and writes Blender code. Two components guide its decisions.

3D subagents bring geometric evidence into modeling. Perception estimates the camera and scene layout, Creator generates object assets, and Verifier checks the assembled scene. Each subagent can select and combine standardized 3D tools (*tool bricks*) into an executable *brick chain*. It runs the chain, reviews the results and returns the evidence the main agent needs. For example, Perception can combine a 3D point map with object masks to locate individual objects in space.

The Evolving Advisor learns from past repairs. An experience bank records each issue, the repair the agent tried and what changed afterward. The advisor distills these records into reusable strategies and estimates how well each works. It uses that history to flag overlooked or persistent errors, rank verification feedback and recommend the most promising repairs.

## Dependencies

### Hardware

Use an NVIDIA GPU with CUDA support for local perception. Our reference setup uses a GeForce RTX 3090 with 24 GB of VRAM. Choose a hosted 3D generator to reserve GPU memory for perception.

### Software

Install Git, Python 3.10 or later and Blender. We use Windows and Blender 5.2. Mathes can set up CUDA-enabled PyTorch or reuse your existing environment.

### Agent and services

1. Main agent. Sign in to Codex with a [ChatGPT plan that includes Codex](https://help.openai.com/en/articles/11369540-using-codex-with-your-chatgpt-plan).
2. 3D subagents. Connect a vision-language model (VLM) API. If you use OpenAI, configure a [separate API key](https://developers.openai.com/codex/auth) for the subagents.
3. Image generation. Connect an image generation and editing API such as Hunyuan Image.
4. 3D generation. Run TRELLIS locally or connect a hosted API such as Hunyuan3D.

### 3D model weights

Mathes lets the subagents choose and combine tools from the set you enable. Reuse existing weights or download the models for your workflow.

- Geometry and pose. [MoGe-2 ViT-S](https://huggingface.co/microsoft/moge-2-vits-normal), [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small/tree/main), [Depth Anything 3 Small](https://huggingface.co/depth-anything/DA3-SMALL), [VGGT](https://huggingface.co/facebook/VGGT-1B) and [SAM 3D Objects](https://huggingface.co/facebook/sam-3d-objects).
- Detection and segmentation. [Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny), [YOLO-World v2](https://docs.ultralytics.com/models/yolo-world), [SAM 2.1 Hiera Tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny/blob/main/sam2.1_hiera_tiny.pt) and [SAM 3](https://huggingface.co/facebook/sam3).
- Local 3D generation. [TRELLIS.2](https://huggingface.co/ilintar/trellis2-gguf/tree/main/q8) with [trellis.cpp](https://github.com/pwilkin/trellis.cpp/releases/tag/v0.8.1), [TRELLIS](https://huggingface.co/microsoft/TRELLIS-image-large) or [TripoSR](https://huggingface.co/stabilityai/TripoSR).
- Optional asset separation. [GeoSAM2](https://huggingface.co/VAST-AI/GeoSAM2) alongside SAM 2.1.

Quickest start. With a VLM for object detection and a hosted 3D API, you only need the MoGe-2 ViT-S and SAM 2.1 Hiera Tiny weights (about 300 MB combined). Add SAM 3 for extra surface masks and targeted mask repair.

## Start with Codex

1. [Download Mathes](https://github.com/adamcwan/mathes/archive/refs/heads/main.zip) and extract it, or run `git clone https://github.com/adamcwan/mathes.git`.
2. Open the project folder in Codex. Have your model paths and provider environment variables ready.
3. In a new chat, ask Codex to set up the project.

> Set up Mathes using DEPLOYMENT.md. Reuse my models and services, then run the local checks.

Restart Codex after setup and reopen the project. For model paths, API settings and terminal commands, see the [deployment guide](DEPLOYMENT.md).

## Reconstruct a scene

Attach a reference image in a new chat and send this prompt.

> Reconstruct this scene with Mathes.

Codex automatically estimates the camera and layout, creates assets and assembles the scene in Blender. It checks the 3D scene, compares the render with your image and refines the reconstruction. You get an editable `.blend` file and a render from the reference viewpoint.

## License

Mathes is available under the [MIT License](LICENSE).

## Citation

If you find Mathes useful in your research, please cite our work.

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
