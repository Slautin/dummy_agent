# Universal LLM Agent

A minimal Python project for a provider-agnostic LLM agent with:

- `BaseLLM` interface
- OpenAI, Anthropic, and HuggingFace adapters
- Tool system with `BaseTool` and `ToolRegistry`
- MCP tool wrapper
- `UniversalAgent` with a tool-calling loop
- Prompt separation for system, tool policy, and domain prompts
- JSONL-backed performance logging and memory
- A simple segmentation workflow example
- A simple two-agent SPM image import and analysis workflow

## Layout

```text
dummy_agent/
  adapters/          Provider implementations
  tools/             BaseTool, registry, MCP wrapper
  prompts/           Prompt sections and builder
  memory.py          Run logs, tool timing, lessons, and recall
  spm.py             Minimal SPM image loading and boundary segmentation
  config.py          Local .env and environment-driven provider setup
  redaction.py       Log-safe redaction for keys, tokens, and secrets
  agent.py           UniversalAgent loop
  llm.py             Provider-neutral chat types and BaseLLM
examples/
  segmentation_workflow.py
tests/
  test_agent.py
```

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Provider SDKs are optional:

```bash
pip install -e ".[openai]"
pip install -e ".[anthropic]"
pip install -e ".[huggingface]"
pip install -e ".[gemini]"
pip install -e ".[mcp]"
```

Local credentials are loaded from `.env`, which is ignored by git. For Gemini:

```bash
cp .env.example .env
```

Then edit `.env`:

```text
AGENT_LLM_PROVIDER=gemini
AGENT_LLM_MODEL=gemini-2.5-flash
GEMINI_API_KEY=your-key
```

The loader also accepts `GOOGLE_API_KEY` if that is the name you already use.

For ChatGPT / OpenAI:

```text
AGENT_LLM_PROVIDER=openai
AGENT_LLM_MODEL=gpt-4o-mini
OPENAI_API_KEY=your-key
```

The OpenAI adapter requests structured output with Chat Completions `response_format={"type": "json_schema", ...}` when the SPM planner asks for a JSON schema.

For local Llama-style models through Ollama, install Ollama separately, then pull a model:

```bash
ollama pull llama3.1:8b
```

Use this `.env` configuration:

```text
AGENT_LLM_PROVIDER=ollama
AGENT_LLM_MODEL=llama3.1:8b
AGENT_LLM_BASE_URL=http://localhost:11434
AGENT_LLM_CONTEXT=8192
```

This route does not need an API key. It is free in the sense that you run the model locally, but it still uses your machine's CPU/GPU and memory. Larger Llama models need substantially more RAM/VRAM.

For Llama through Hugging Face Hub / Inference Providers:

```text
AGENT_LLM_PROVIDER=llama_hf
AGENT_LLM_MODEL=meta-llama/Meta-Llama-3.1-8B-Instruct
HUGGINGFACEHUB_API_TOKEN=your-token
HUGGINGFACE_PROVIDER=together
```

The Hugging Face adapter uses chat completions and requests structured output with `response_format={"type": "json_schema", ...}` when the planner asks for a JSON schema. Structured-output support depends on the selected Hugging Face inference provider and model; providers that do not support it may reject the request.

## Run The Example

```bash
python examples/segmentation_workflow.py
```

The example uses a local fake LLM so it runs without credentials. Real adapters can be passed into `UniversalAgent` with the same interface.

For a two-agent SPM prototype:

```bash
python examples/two_agent_spm_workflow.py
```

This creates a synthetic numeric SPM grid, then runs:

1. an import agent using `SPMImportTool`
2. an analysis agent using `SPMAnalysisTool`

The import tool supports CSV/TXT numeric grids locally. It also includes a SciFiReaders MCP-backed import path for instrument formats when the optional `spm` extra is installed:

```bash
pip install -e ".[spm]"
```

SciFiReaders is a pycroscopy package for extracting scientific files into `sidpy.Dataset` objects. Its documented SPM readers include Asylum Research `ARhdf5` / `ibw`, Omicron `asc`, and Nanonis `dat` formats. MCP-specific wiring is isolated in `dummy_agent.scifireaders_mcp`, while local CSV/TXT fallback remains in `dummy_agent.spm.load_spm_image()`.

The SciFiReaders MCP server source exposes these tools:

- `list_readers`: list registered SciFiReaders reader classes
- `read_file`: read a scientific file with the selected reader
- `read_scifireaders_file`: alias for `read_file`

The read tools accept:

```python
{
    "file_path": "/path/to/file.ibw",
    "return_mode": "data",  # "file", "data", or "both"
}
```

For agent use, `SciFiReadersMCPImportTool` wraps this MCP call and exposes it to the LLM as `import_spm_image`. Use `return_mode="data"` or `"both"` when you want inline image analysis; `return_mode="file"` only writes a NeXus-compatible `.nxs.h5` file.

Imported SPM data is normalized into a multichannel `SPMImage`. Each acquired dataset becomes an `SPMChannel` with its own:

- numeric data
- units
- quantity/title
- dimensions
- metadata
- `original_metadata`

The selected channel, such as `height`, is only the primary view. The object still carries all available channels, so the analysis agent can compare height, amplitude, phase, or other acquired signals when choosing a robust workflow.

Channel lookup is strict. If an agent requests a missing channel, `SPMImage.get_channel(...)` raises `ChannelNotFoundError` with the available channel names instead of silently falling back to another channel. This prevents a workflow from accidentally analyzing height data when it asked for phase, amplitude, or another signal.

Launch the MCP server with the installed console script:

```bash
scifireaders-mcp
```

or, from this project's virtual environment:

```bash
.venv/bin/scifireaders-mcp
```

Do not use `python -m SciFiReaders.mcp.scifireaders_mcp` as the notebook command. The SciFiReaders source defines `main()`, but the module does not call it when executed with `-m`, so the subprocess exits and the MCP client reports a connection error.

There is also a notebook template for a more realistic MCP workflow:

```text
notebooks/spm_mcp_analysis_template.ipynb
```

It includes cells to launch/call a SciFiReaders MCP server over stdio, discover available tools, import an SPM file through the selected MCP tool, normalize the returned payload, and run the prototype boundary analysis.

For the full current import-and-processing workflow, use:

```text
notebooks/spm_mcp_processing_workflow.ipynb
```

It imports through SciFiReaders MCP, converts the payload to a multichannel `SPMImage`, sends that shared JSON object to a separate SPM Processing MCP server, measures candidate components, compares supporting channels, visualizes an overlay, and saves JSON artifacts that can be passed to another agent.

For the agentic version, where the workflow is selected from the user prompt instead of hardcoded in notebook cells, use:

```text
notebooks/spm_agentic_analysis_workflow.ipynb
```

That notebook imports through SciFiReaders MCP, passes `SPMImage` JSON plus a query to `SPMAnalysisAgent`, and lets the agent choose processing tools through the SPM Processing MCP server. User feedback can be recorded into `.agent_memory/spm_agentic_notebook/` and recalled on later runs.

By default the notebook uses the deterministic fallback planner. To use a real LLM planner, configure `.env` and set:

```python
USE_REAL_LLM = True
```

Then `SPMAnalysisAgent` receives `llm=create_llm_from_env()` and asks the provider to return a JSON `SPMAnalysisPlan`. If the LLM response is invalid, the agent falls back to the deterministic planner.

For Gemini, the planner uses structured output with a JSON schema, so the response is constrained to the `SPMAnalysisPlan` shape before local validation and repair. The notebook disables fallback by default in the real Gemini workflow, so it will not silently run the deterministic planner.

The processing server can be launched with:

```bash
spm-processing-mcp
```

During notebook development it is also launched directly through the active Python interpreter:

```bash
python -c "from dummy_agent.spm_processing_mcp import main; main()"
```

For a minimal SPM segmentation-agent prototype:

```bash
python examples/spm_segmentation_agent_workflow.py
```

The segmentation layer is intentionally small and composable:

- `inspect_spm_channels`: summarize channels, units, value ranges, metadata keys, and original metadata keys
- `normalize_spm_channel`: normalize a selected channel with min-max, robust percentile, z-score, zero-center, or absolute value
- `filter_spm_image`: apply median/mean/gaussian filtering, line correction, or simple plane subtraction
- `compute_spm_edges`: compute gradient, laplace, dependency-free `canny_simple`, or optional real `canny_skimage`
- `segment_spm_regions`: threshold edge/processed images and clean small components
- `morphology_spm_mask`: refine masks with dilate, erode, open, close, fill holes, remove small objects, or skeletonize
- `measure_spm_components`: measure area, centroid, bbox, orientation, eccentricity, and per-channel means
- `compare_spm_channels`: compare signal inside and outside a mask across channels

Each tool returns JSON-serializable payloads with operation history. That history is the knowledge trail the agent can carry between tool calls and later summarize in its final answer.

The agentic SPM layer is split into small pieces:

- `SPMAnalysisAgent`: plans from the prompt, channel summary, and memory; executes and summarizes the result
- `SPMWorkflowExecutor`: resolves dataflow between tool calls and records artifacts
- `MCPStdioToolClient`: calls the separate SPM Processing MCP server
- `SPMAnalysisMemory`: stores prior runs, compact lessons, and user feedback
- `SPMAnalysisPlan`: serializable workflow with tool names, arguments, and reasons

Real Canny edge detection is optional:

```bash
pip install -e ".[image]"
```

Without that extra, use `canny_simple` or the gradient/laplace methods. If the agent requests `canny_skimage` without `scikit-image`, the tool raises a clear install error instead of silently switching algorithms.

The example also writes memory and performance records into `.agent_memory/`:

```text
.agent_memory/
  runs.jsonl       One record per agent run, including duration and tool calls
  lessons.jsonl    Human or auto-generated lessons recalled in future runs
```

## Secrets And Local Config

Keep API keys outside source code. Copy `.env.example` to `.env`, then fill only the provider key you need:

```bash
cp .env.example .env
```

```text
AGENT_LLM_PROVIDER=openai
AGENT_LLM_MODEL=gpt-4.1-mini
OPENAI_API_KEY=...
```

`.env` and `.env.*` are ignored by git. The project can load them without adding `python-dotenv`:

```python
from dummy_agent import create_llm_from_env, load_env_file

load_env_file(".env")
llm = create_llm_from_env()
```

Provider keys are passed directly to adapters and are not written into memory. Performance logs run through redaction before being saved, so keys, tokens, passwords, cookies, and authorization values are replaced with `[REDACTED]`.

To try a real provider after setting `.env`:

```bash
python examples/provider_from_env.py
```

## Design

The core loop is deliberately small:

1. Build messages from separated prompt sections.
2. Send user input and tool schemas to a `BaseLLM`.
3. Execute requested tools through `ToolRegistry`.
4. Feed tool results back to the LLM.
5. Stop when the model returns a final assistant message or the max iteration count is reached.

Adapters translate between provider SDK shapes and the shared `LLMResponse` / `ToolCall` dataclasses.

## Memory And Performance

`JsonlMemoryStore` gives the agent a small persistent memory:

```python
from dummy_agent import JsonlMemoryStore, UniversalAgent

memory = JsonlMemoryStore(".agent_memory")
memory.add_lesson("For segmentation tasks, call segment_text before answering.")

agent = UniversalAgent(llm=llm, tools=tools, prompts=prompts, memory=memory)
result = agent.run("Segment this text...")
```

On each run, the agent records:

- run id
- input and final answer
- total duration
- LLM provider, model, latency, requested tool count, and usage metadata when available
- number of LLM/tool iterations
- tool names, arguments, output, timing, and errors
- retrieved memories that were injected into the prompt
- simple auto-lessons such as which tools worked in a previous workflow

Before the next run, `memory.recall(user_input)` returns relevant previous lessons and run summaries. `UniversalAgent` injects those into the system prompt under a `Memory` section.
