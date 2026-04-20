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
pip install -e ".[mcp]"
```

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
