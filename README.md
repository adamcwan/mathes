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

![Overview of Mathes: 3D subagents, evolving advisor, and reconstruction results.](assets/teaser.webp)

**Overview of Mathes**. Our multi-agent harness enables coding agents to reconstruct complex 3D scenes through specialized 3D subagents and experience-guided refinement. The right shows diverse reconstruction results across different scene types.

## Abstract

Coding agents have demonstrated strong 3D generation capabilities, yet accurate single-view 3D scene reconstruction remains a challenge. Their reconstruction decisions primarily rely on 2D observations, leading to frequent spatial inconsistency, missing details, and physical implausibility. Specialized 3D modules can help bridge this 2D-3D gap. However, existing methods often confine coding agents to limited stages of predefined 3D pipelines, severely limiting agents' capability. To address these limitations, we propose Mathes, a multi-agent harness framework that enables coding agents to flexibly orchestrate 3D modules and improve their use through experience. Specifically, 3D subagents autonomously orchestrate standardized 3D tool bricks into executable pipelines, review their results, and return reliable 3D evidence to the main agent, reducing tool orchestration overhead. Meanwhile, we design an evolving advisor to abstract past reconstruction issues and repair outcomes into reusable strategies, guiding agents to prioritize promising repairs. Extensive experiments on Mathes-Bench demonstrate that Mathes outperforms GPT-6 Astra across multiple metrics and generalizes across foundation models and consistently outperforms different coding harnesses.

## TODO

- [ ] Release the code — **Coming soon.**
