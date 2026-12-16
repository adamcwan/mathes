# Deploy Mathes

[Home](README.md) · [中文指南](README.zh-CN.md) · [Install](#install-the-checkout) · [Models](#local-models) · [Connect Codex](#codex) · [Troubleshooting](#troubleshooting)

Use this guide to set up Mathes in the project folder. You can [ask Codex to do the setup](README.md#start-with-codex) or run the commands below yourself. All workers share your provider, model and concurrency settings in `mathes.json`.

## Before installing

- Install Git, Python 3.10 or later and Blender. The commands below use Windows PowerShell. Our reference setup uses Blender 5.2.
- Prepare an NVIDIA GPU with CUDA for local perception. You can use an existing [PyTorch](https://pytorch.org/) environment or let Mathes create one.
- Sign in to [Codex](https://help.openai.com/en/articles/11369540-using-codex-with-your-chatgpt-plan) for the main agent. Prepare a VLM API for the 3D subagents, an image editing API and a local or hosted 3D generator. With OpenAI, configure an [API key](https://developers.openai.com/codex/auth) for VLM calls separately from Codex sign-in.
- Choose models and services whose terms cover your intended use. Connected services process the inputs you send, including reference images, crops, renders and scene descriptions. Usage follows the provider accounts you configure.

## Install the checkout

For a Git checkout, run `git clone https://github.com/adamcwan/mathes.git` and `cd mathes`. For a downloaded archive, open the extracted project folder. Run the following commands in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
mathes init
mathes models list
```

In Bash, activate the environment with `source .venv/bin/activate`. The `mathes` command also works as `python -m native3d.cli` from the source root.

### Quick setup with hosted 3D generation

1. Open `mathes.json` and configure your [providers](#providers). For the example accounts, supply `MATHES_LLM_URL`, `MATHES_LLM_KEY` and `MATHES_GEN_KEY` in the environment.
2. Set `local_models.install` to `["moge2", "sam2"]` and `modules.creator.mesh_fallback` to `null`. Keep `modules.creator.mesh` set to `"cloud_mesh"`. Perception uses the VLM for object boxes.
3. Download the [two checkpoints and source trees](#download-the-reference-weights) and place them under `paths.models`. Point `paths.vision_python` at an existing environment or [create one](#managed-vision-environment) with `mathes setup --apply`.
4. Run the [connection checks](#connect-a-host), install the project skills and register the service in Codex.

For extra surface masks and targeted mask repair, add `sam3` to the install list. The full example also selects `trellis_cpp` as a local mesh fallback.

### Which settings are active?

Use `--config` to select a file explicitly or `MATHES_CONFIG` to set a default. The CLI then looks for `mathes.json` in the current directory, the checkout and finally the bundled example. Paths in the user configuration resolve relative to that file. Give host processes its absolute path.

`mathes init` creates `mathes.json` from the [example](mathes.json.example) and preserves existing files. Make your edits in `mathes.json`. Mathes applies them to the engine defaults in `configs/deployed_codex_compact.json`. Restart the service after changes. Redeploy the skills when moving the checkout, interpreters, Blender executable or config file.

## Providers

Provider **names** such as `main_llm` are local aliases. Their **types** select the adapter. The template uses three environment variables.

| Name | Value to supply |
| --- | --- |
| `MATHES_LLM_URL` | A full provider API base matching the configured protocol. For Azure Responses this typically ends in `/openai/v1/`. |
| `MATHES_LLM_KEY` | Credential for the language and vision models used by the experts. |
| `MATHES_GEN_KEY` | Credential for the example shared image and mesh account. Separate accounts are supported. |

Set these variables in the environment used to launch Codex and the service. On Windows you can use **Environment Variables → User variables**, then restart the app. Store credentials in your operating system or secret manager. Use variable **names** in chat, in `api_key_env` and in the MCP configuration. You can also use `api_key_file` for a private file outside the checkout. Environment references such as `${MATHES_LLM_URL}` resolve the URL at runtime.

### Language and vision models

Choose `azure_responses`, `openai_responses` or `chat_completions` to match your endpoint. Select models that support image inputs, structured output, tool calls and the configured reasoning settings. Use the model names from your provider. For example, replace `providers.main_llm` with the following object, using your own deployment names.

```json
{
  "type": "openai_responses",
  "base_url": "${MATHES_LLM_URL}",
  "api_key_env": "MATHES_LLM_KEY",
  "model": "your-vision-model",
  "models": {
    "taxonomy": "your-taxonomy-model"
  },
  "max_concurrency": 8
}
```

The provider's `model` applies to ordinary roles. Use `models` for role overrides such as `models.taxonomy`, `models.review` or `models.bg_camera`. Run `mathes doctor --json` to inspect the effective provider, model, reasoning effort and output budget.

Each automatic selector uses its own specialist's endpoint, credentials, deployment and concurrency limits. To choose a separate deployment for selection, set `models.perception_plan`, `models.creator_plan` or `models.verifier_plan` on the corresponding provider. For example, setting `models.creator_plan` changes only the Creator selector.

| Configuration location | Binding |
| --- | --- |
| `modules.perception.llm` | Inventory, structure, pose and visual audit |
| `modules.creator.llm` | Generation decisions |
| `modules.creator.review`, `correction`, `cache_judge` | Optional separate providers for reviews, corrections and cache decisions |
| `modules.verifier.llm` | Verifier default |
| `modules.advisor.llm` | Default for effect, taxonomy and global advice |
| `modules.verifier.roles` | Provider alias per role, e.g. `{"visual_global_priority":"review_llm"}` |
| `modules.creator.fine_grained.llm` | Optional provider for decomposition planning and conditional repair review |

Use `modules.verifier.visual_overview` to control the full-frame visual review. For the recommended settings, keep the role presets and change only the provider and model names you need.

### Image and mesh providers

For image generation and editing, choose from `tokenhub_image`, `openai_image` and `openrouter`. The compatible image editing adapter expects multipart image inputs and base64 output in `data[0].b64_json`. Mesh choices are `hunyuan3d`, `http_mesh`, `trellis` and `triposr`. The example uses Hunyuan Image and Hunyuan3D, with local TRELLIS as a fallback.

For custom service URLs, use `endpoint` for TokenHub Image, `submit_url` and `query_url` for the standard Hunyuan3D adapter, and `base_url` for OpenAI Image, OpenRouter, HTTP mesh or the direct Hunyuan 3.6 adapter.

**Cloud mesh generation.** Set `modules.creator.mesh_fallback` to JSON `null` and remove `trellis_cpp` from `local_models.install` to use the cloud provider exclusively.

**To use local TRELLIS for all mesh generation**, keep the template's `local_mesh` provider and `trellis_cpp` in the install list. Set these fields in `modules.creator` and keep your image account configured.

```json
{
  "llm": "main_llm",
  "image": "image_gen",
  "mesh": "local_mesh",
  "mesh_fallback": null
}
```

**To use independent API accounts**, these two provider entries can replace `image_gen` and `cloud_mesh` inside `providers`. For this mesh adapter set `modules.creator.mesh_fallback` to `null`. Supply the referenced endpoint and credential variables.

```json
{
  "image_gen": {
    "type": "openai_image",
    "base_url": "${MATHES_IMAGE_URL}",
    "model": "your-image-model",
    "api_key_env": "MATHES_IMAGE_KEY",
    "image_slots": 4
  },
  "cloud_mesh": {
    "type": "http_mesh",
    "base_url": "${MATHES_MESH_URL}",
    "model": "your-mesh-model",
    "api_key_env": "MATHES_MESH_KEY",
    "mesh_slots": 8
  }
}
```

The HTTP mesh adapter uses bearer authentication. `POST /jobs` accepts multipart fields `image`, `prompt` and `model` and returns `task_id`. `GET /jobs/{task_id}` reports `queued`, `running`, `completed` or `failed`. `GET /jobs/{task_id}/mesh` returns a GLB when complete. If the provider has a different interface, use a compatible adapter. Preserve job IDs when submission status is uncertain.

## Local models

Select the dependencies to prepare in `local_models.install` and the active tools in `modules.perception` and `modules.creator`. To reuse a model directory, set `paths.models` to its root.

| Goal | Local model IDs |
| --- | --- |
| Primary perception with cloud mesh generation | `moge2`, `sam2` |
| Text-only surface masks and targeted mask repair | Add `sam3`, as in the template |
| Local TRELLIS mesh generation or fallback | Add `trellis_cpp` for the native backend, or `trellis` for the Python backend |
| Alternative Perception evidence | Add the relevant `dino`, `da3_small`, `vggt`, `yolo_world` or `sam3d` entry |
| Optional advisor text similarity | Add `advisor_minilm` |

The default Perception settings use `moge2` for geometry, `vlm_detect` for object boxes and `sam2` for masks. Additional geometry options are `da3_small` and `vggt`. SAM 3D Objects provides an optional layout estimate.

### Download the reference weights

The [model list](README.md#3d-model-weights) links to all weight sources. For the two-model setup, put the [MoGe source](https://github.com/microsoft/MoGe) in `third_party/MoGe/` and the [SAM 2 source](https://github.com/facebookresearch/sam2) in `third_party/sam2/` under `paths.models`. Download the first two files below and use the [directory layout](#managed-vision-environment) to place them. The sizes refer to disk space.

| Component | Files to select | Approximate size |
| --- | --- | --- |
| [MoGe-2 ViT-S](https://huggingface.co/microsoft/moge-2-vits-normal) | `model.pt` from `microsoft/moge-2-vits-normal` | 141 MB |
| [SAM 2.1 Hiera Tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny/blob/main/sam2.1_hiera_tiny.pt) | `sam2.1_hiera_tiny.pt` for the original SAM 2 code | 156 MB |
| [SAM 3](https://huggingface.co/facebook/sam3) | Request access to the model and download the Transformers weights, tokenizer, processor and configuration together. | 3.44 GB |
| Native TRELLIS.2 | Use the [Q8 folder](https://huggingface.co/ilintar/trellis2-gguf/tree/main/q8) with [trellis.cpp v0.8.1](https://github.com/pwilkin/trellis.cpp/releases/tag/v0.8.1). Select the seven files below for the default resolution. | 6.36 GB |

For the native mesh backend at 512 resolution, put `dinov3.gguf`, `ss_flow.gguf`, `ss_dec.gguf`, `shape_flow_512.gguf`, `shape_dec.gguf`, `tex_flow_512.gguf` and `tex_dec.gguf` together in the model directory.

### Managed vision environment

Run `mathes setup` to preview the plan. Run `mathes setup --apply` to create the vision environment and install the selected Python dependencies. Set `--torch-index` to a compatible PyTorch wheel index if needed. To reuse an existing installation, set `paths.vision_python` to its interpreter.

You can also import a local model bundle. Replace the example path with the directory containing the folders listed below.

```powershell
mathes models install --from /absolute/path/to/model-bundle --dry-run
mathes models install --from /absolute/path/to/model-bundle
mathes doctor --json
```

The importer validates required artifacts, keeps links inside the bundle and preserves existing files. You can add `sha256.json` mapping relative filenames with forward slashes to lowercase SHA-256 hashes for every selected file. Use [configs/models.json](configs/models.json) to check required markers. Copy complete model directories with their package data and runtime dependencies.

| ID | Layout under `paths.models` |
| --- | --- |
| `moge2` | `weights/moge/model.pt` and `third_party/MoGe/moge/model/v2.py` in the full MoGe source tree |
| `sam2` | `weights/sam2/sam2.1_hiera_tiny.pt` and the full `third_party/sam2/` repository with SAM2.1 tiny config |
| `sam3` | `weights/sam3/` with model, processor, tokenizer and config for the Transformers implementation |
| `trellis_cpp` | `trellis_cpp/trellis-cli.exe` or `trellis_cpp/trellis-cli`, runtime libraries and matching GGUF files. Higher resolutions require additional flow files. |
| `trellis`, `triposr` | A dedicated Python environment, code under `<id>/source/` and checkpoints under `<id>/`. Configure `python`, `source_dir` and `model_dir` under `local_models.<id>`. |
| `dino`, `da3_small` | Complete snapshots under `weights/dino/` or `weights/da3_small/` |
| `yolo_world` | `weights/yolo_world/yolov8s-worldv2.pt` and [CLIP ViT-B/32](https://github.com/openai/CLIP) at `weights/clip/ViT-B-32.pt` |
| `vggt` | `weights/vggt/` plus the compatible `harmony/vggt/` and `harmony/floorplan/` implementation |
| `sam3d` | `weights/sam3d_stage1/`, `third_party/sam3d-stage1/` and `third_party/dinov2-sam3d/` in a compatible environment |
| `advisor_minilm` | `advisor/tokenizer.json` and `advisor/onnx/model_quint8_avx2.onnx` |

Override individual locations with `paths.weights`, `paths.third_party`, `paths.harmony_root` or `paths.vggt_python` as needed. For native TRELLIS set `local_models.trellis.executable` and `local_models.trellis.model_dir`. Use `mathes models list` to check the required files.

For the separate `dav2` relative-depth brick, place [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small/tree/main) at `weights/depth_anything/depth_anything_v2_vits.pth` and its [source tree](https://github.com/DepthAnything/Depth-Anything-V2) at `third_party/Depth-Anything-V2/`. Select this provider through the depth brick.

### Let the subagents choose tools

The example starts each specialist on its recommended workflow. To enable automatic selection, review the [available choices](configs/expert_chains.example.json) and select the providers you have installed. Perception selects from the allowed tools installed locally. Creator uses the enabled mesh providers in the list. To customize the choices, pass `--overlay` with a local copy of the example adjusted to your providers.

```powershell
python scripts/compose_expert_config.py --base mathes.json --auto perception creator verifier --creator-wait 6 --out .runtime/experts.json
mathes --config .runtime/experts.json check
```

List the specialists you want after `--auto`. Each enabled specialist can make one additional selection call per task, asset batch or review. Use the new file for both `mathes --config .runtime/experts.json deploy-skills` with the destinations below and the service's `--config` argument. Check the selected services with `mathes --config .runtime/experts.json doctor --json`. Keep the generated file private.

## Concurrency

`concurrency.image` and `concurrency.mesh` cap independent queues. Each account has `image_slots` and `mesh_slots`. Give aliases of the same upstream quota the same `quota_group` to avoid double counting. Setting a stage cap to `null` uses the available account capacity. For a single account authorized for 24 mesh jobs, set `mesh_slots` to 24 and `concurrency.mesh` to 24 or `null`. The template's six slots are a starting value.

`creator_llm`, `perception_llm` and `verifier_llm` limit the three expert queues. `providers.<name>.max_concurrency` can cap a shared provider. `local_blender`, `local_gpu`, `cache_judges` and `verifier_mesh_workers` govern local resources. Match the GPU limit to the memory available on the selected device.

## Connect a host

In the project root, activate the service environment and run these commands. Use the same configuration file for the service and skills.

```powershell
mathes doctor --json
mathes check
mathes deploy-skills --destination ./.agents/skills --agents-destination ./.codex/agents
(Get-Command mathes).Source
(Resolve-Path ./mathes.json).Path
```

The first command reports model locations, package availability, credentials and effective limits. The second starts a local test service and reports `tools_ok`. Add `--reference /absolute/path/to/input.png` to `mathes check` to test Blender initialization. A first reconstruction exercises remote models and quotas.

The deployment command installs the skills and Perception role in this checkout. It records backups under `paths.workspace/skill_deployments/`. Use the last two commands to get the paths for the example below. In Bash, use `command -v mathes` and `echo "$(pwd)/mathes.json"`.

### Codex

In a [trusted project](https://developers.openai.com/codex/config-basic/), add this block to `.codex/config.toml` in the project root. Update the existing block if it already exists. Replace both paths using forward slashes and include the environment variable names your providers need.

```toml
[mcp_servers.native-agent-3d]
command = "/absolute/path/to/mathes"
args = ["--config", "/absolute/path/to/mathes.json", "serve"]
env_vars = ["MATHES_LLM_URL", "MATHES_LLM_KEY", "MATHES_GEN_KEY"]
startup_timeout_sec = 60
tool_timeout_sec = 900
```

Restart Codex with those variables available and reopen the project. Codex starts the service as needed. The [MCP timeouts](https://developers.openai.com/codex/mcp/) give Blender operations and asset batches time to finish.

### Check the connection

In a new chat, send this request.

> Use this project’s agentic-3d-reconstruction skill and call get_runtime_status on native-agent-3d. Confirm the active config path and connection status.

Look for the project skill in `.agents/skills`, the expected configuration path and `consistent: true`. Then [attach an image and reconstruct a scene](README.md#reconstruct-a-scene).

### Other coding agents

Register the following command as a stdio MCP server. Supply absolute paths and pass through your provider environment variables. Point the agent to the installed `agentic-3d-reconstruction` skill. Use the [first reconstruction prompt](README.md#reconstruct-a-scene) with a reference image.

```sh
mathes --config /absolute/path/to/mathes.json serve
```

## Editable assemblies

To make individual objects in a generated assembly editable, enable Creator's optional decomposition step. Keep SAM 2.1 installed and add a compatible [GeoSAM2 source tree](https://github.com/VAST-AI-Research/GeoSAM2) and [checkpoint](https://huggingface.co/VAST-AI/GeoSAM2). The source must expose `build_sam2_video_predictor_geosam2` in `sam2/build_sam.py`, the matching `sam2/sam2_video_predictor_geosam2.py` and `configs/geosam2.yaml`. The two SAM implementations run in separate processes.

Merge these fields into the existing configuration. Keep the provider settings, install list and other module entries.

```json
{
  "modules": {
    "creator": {
      "fine_grained": {
        "enabled": true, "max_assets": 5, "deadline_seconds": 240,
        "repair_review": true, "cache": true
      }
    }
  },
  "concurrency": {"decomposition_assets": 5, "decomposition_llm": 4},
  "local_models": {
    "decomposition": {
      "geosam2_source": "./.runtime/models/third_party/GeoSAM2",
      "geosam2": "./.runtime/models/weights/geosam2/geosam2.pt"
    }
  }
}
```

The worker uses `paths.vision_python` unless `local_models.decomposition.python` overrides it. Install the `decomposition` extra in the worker environment, e.g. `python -m pip install -e ".[decomposition]"` from the checkout with that environment activated. If the environment already provides OpenCV, install the remaining packages from [pyproject.toml](pyproject.toml) individually to avoid conflicting OpenCV distributions. CUDA, PyTorch, SAM2, GeoSAM2 and a standalone OpenGL 3.3 context are required. `extra_packages` can point to a separate package directory.

The host reviews each package and chooses assemblies to split. Supply a static, single-material mesh with UVs and a packed color texture. The model plans the structure and can review repair alternatives. Local geometry code cuts the existing mesh, fills surfaces and transfers materials. The deadline includes queue time. The original stays available throughout the process.

Inspect `decompositions/<id>/index.json` and the preview before using a split. `assembled_path` contains the grouped asset. `support_path` contains the parent alone. You can edit the parts individually in Blender. Verification treats the assembly as one asset. Set `enabled` to `false` and restart to use standard delivery for future runs.

## Advisor similarity

The advisor starts with repair history. To supply optional similarity hints with [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), add `advisor_minilm` to `local_models.install`, install `python -m pip install -e ".[advisor]"` in the service environment, and run `mathes advisor-install` or import the matching files. Enable `modules.advisor.embedding` and restart. The encoder runs on CPU. Text similarity helps the advisor find relevant past repairs to review.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| `mathes` command missing | Activate the service environment. Try `python -m native3d.cli --help` in the checkout. |
| `doctor` reports an unavailable model | Compare the selected model IDs and configured paths with `mathes models list`. Check the actual vision interpreter and CUDA visibility. |
| Service connects but inference fails | Verify provider credentials in both processes, deployment IDs, endpoint protocol, image support and quota. |
| Host executes the wrong launcher | Reinstall skills with the same absolute config used by the service and reconnect. Inspect the path-resolved copy. |
| Existing task is still running | Collect the original task or batch. The batch ID lets you resume work and keep a single submission. |
| Split disabled or unavailable | Check `doctor` warnings, the worker interpreter, GeoSAM2 source and the packaged asset. The original is still usable. |
| Unexpected verification result | Compare the checked snapshot, evidence and final scene revision. Inspect contacts and hidden geometry from a second angle in Blender. |
