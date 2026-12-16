# Mathes

Use GPT-6.1-Sol / high for the host, Perception, Creator planning, correction, decomposition and cache/front judges. Preserve the Verifier presets and output budgets in `configs/deployed_codex_compact.json`. The two regions, visual_plausibility, visual_global, effect and global_advice use GPT-6.1-Sol / low. Taxonomy uses GPT-5.6-Sol / low. Only visual_global_priority uses medium (2048 output tokens). The full-frame visual_overview observer uses high. Keep recommendation decay independent of effort (enabled, weight 10).

For scene reconstruction, use the path-resolved `agentic-3d-reconstruction` skill installed by `mathes deploy-skills` and the connected `native-agent-3d` MCP tools. Keep source engineering separate from run artifacts. See README.md for local startup and host connection.

Use tool results and compact specialist cards during reconstruction. Inspect a full graph or report only for a specific evidence question or correction. Reserve source inspection and usage auditing for engineering work. When independent modeling is finished, call `await_asset_batch` for the original batch with the default 600-second wait. If the host yields, resume the same wait without frequent polling. Preserve image content types. Recovery files record phase state and do not compact the host context.
