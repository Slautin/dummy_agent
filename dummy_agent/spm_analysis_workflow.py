from __future__ import annotations

import json
from typing import Any, Protocol

from dummy_agent.spm import SPMImage
from dummy_agent.spm_analysis_models import SPMAnalysisPlan, SPMAnalysisStep, SPMWorkflowExecution
from dummy_agent.spm_processing import (
    ProcessedSPMImage,
    SPMMask,
    compare_spm_channels,
    compute_spm_edges,
    filter_spm_image,
    inspect_spm_channels,
    measure_spm_components,
    morphology_spm_mask,
    normalize_spm_channel,
    segment_spm_regions,
)


class AsyncToolClient(Protocol):
    async def list_tools(self) -> list[dict[str, Any]]:
        raise NotImplementedError

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        raise NotImplementedError


class DirectSPMProcessingClient:
    """In-process client with the same contract as the SPM Processing MCP server."""

    async def list_tools(self) -> list[dict[str, Any]]:
        return _static_processing_tools()

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        if tool_name == "inspect_spm_channels":
            return inspect_spm_channels(SPMImage.from_json(str(arguments["spm_json"])))
        if tool_name == "normalize_spm_channel":
            image = normalize_spm_channel(
                SPMImage.from_json(str(arguments["spm_json"])),
                channel=str(arguments["channel"]),
                method=str(arguments.get("method", "robust_percentile")),
                lower_percentile=float(arguments.get("lower_percentile", 1.0)),
                upper_percentile=float(arguments.get("upper_percentile", 99.0)),
            )
            return {"image_json": image.to_json(), "shape": list(image.shape), "history": image.operation_history}
        if tool_name == "filter_spm_image":
            image = filter_spm_image(
                ProcessedSPMImage.from_json(str(arguments["image_json"])),
                method=str(arguments.get("method", "median")),
                size=int(arguments.get("size", 3)),
                sigma=float(arguments.get("sigma", 1.0)),
            )
            return {"image_json": image.to_json(), "shape": list(image.shape), "history": image.operation_history}
        if tool_name == "compute_spm_edges":
            image = compute_spm_edges(
                ProcessedSPMImage.from_json(str(arguments["image_json"])),
                method=str(arguments.get("method", "gradient_magnitude")),
                sigma=float(arguments.get("sigma", 1.0)),
                low_threshold=_optional_float(arguments.get("low_threshold")),
                high_threshold=_optional_float(arguments.get("high_threshold")),
            )
            return {"image_json": image.to_json(), "shape": list(image.shape), "history": image.operation_history}
        if tool_name == "segment_spm_regions":
            mask = segment_spm_regions(
                ProcessedSPMImage.from_json(str(arguments["image_json"])),
                threshold_method=str(arguments.get("threshold_method", "percentile")),
                percentile=float(arguments.get("percentile", 95.0)),
                std_factor=float(arguments.get("std_factor", 1.0)),
                min_component_pixels=int(arguments.get("min_component_pixels", 10)),
            )
            return {
                "mask_json": mask.to_json(),
                "shape": list(mask.shape),
                "active_pixels": _active_pixels(mask),
                "parameters": mask.parameters,
            }
        if tool_name == "morphology_spm_mask":
            mask = morphology_spm_mask(
                SPMMask.from_json(str(arguments["mask_json"])),
                operation=str(arguments["operation"]),
                radius=int(arguments.get("radius", 1)),
                min_component_pixels=int(arguments.get("min_component_pixels", 10)),
            )
            return {
                "mask_json": mask.to_json(),
                "shape": list(mask.shape),
                "active_pixels": _active_pixels(mask),
                "parameters": mask.parameters,
            }
        if tool_name == "measure_spm_components":
            table = measure_spm_components(
                SPMImage.from_json(str(arguments["spm_json"])),
                SPMMask.from_json(str(arguments["mask_json"])),
                measure_channels=list(arguments.get("measure_channels") or []),
            )
            return {"components_json": table.to_json(), "component_count": len(table.components), "notes": table.notes}
        if tool_name == "compare_spm_channels":
            return compare_spm_channels(
                SPMImage.from_json(str(arguments["spm_json"])),
                SPMMask.from_json(str(arguments["mask_json"])),
                channels=list(arguments["channels"]),
            )
        raise ValueError(f"Unknown SPM processing tool: {tool_name}")


class MCPStdioToolClient:
    """Simple stdio MCP client that opens one short session per tool call."""

    def __init__(self, command: str, args: list[str] | None = None) -> None:
        self.command = command
        self.args = args or []

    async def list_tools(self) -> list[dict[str, Any]]:
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("Install the 'mcp' extra to list MCP tools over stdio.") from exc

        server = StdioServerParameters(command=self.command, args=self.args)
        async with stdio_client(server) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                return [_mcp_tool_to_dict(tool) for tool in tools.tools]

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("Install the 'mcp' extra to call MCP tools over stdio.") from exc

        server = StdioServerParameters(command=self.command, args=self.args)
        async with stdio_client(server) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments)
                return extract_mcp_payload(result)


class SPMWorkflowExecutor:
    def __init__(self, tool_client: AsyncToolClient) -> None:
        self.tool_client = tool_client

    async def available_tools(self) -> list[dict[str, Any]]:
        if hasattr(self.tool_client, "list_tools"):
            return await self.tool_client.list_tools()
        return _static_processing_tools()

    async def inspect(self, spm_image_json: str) -> dict[str, Any]:
        result = await self.tool_client.call_tool("inspect_spm_channels", {"spm_json": spm_image_json})
        if not isinstance(result, dict):
            raise TypeError(f"Expected dict from inspect_spm_channels, got {type(result).__name__}")
        return result

    async def execute(self, plan: SPMAnalysisPlan, spm_image_json: str) -> SPMWorkflowExecution:
        artifacts: dict[str, str] = {"spm_json": spm_image_json}
        outputs: list[dict[str, Any]] = []
        last_image_json: str | None = None
        last_mask_json: str | None = None

        for step in plan.steps:
            arguments = _resolve_arguments(
                step,
                spm_image_json=spm_image_json,
                last_image_json=last_image_json,
                last_mask_json=last_mask_json,
            )
            result = await self.tool_client.call_tool(step.tool_name, arguments)
            result = _coerce_tool_result(step.tool_name, result, arguments)

            output = {"tool_name": step.tool_name, "arguments": arguments, "result": result, "reason": step.reason}
            outputs.append(output)

            if "image_json" in result:
                last_image_json = str(result["image_json"])
                artifacts[f"{step.tool_name}_image_json"] = last_image_json
            if "mask_json" in result:
                last_mask_json = str(result["mask_json"])
                artifacts[f"{step.tool_name}_mask_json"] = last_mask_json
                artifacts["mask_json"] = last_mask_json
            if "components_json" in result:
                artifacts["components_json"] = str(result["components_json"])
            if step.tool_name == "compare_spm_channels":
                artifacts["comparison_json"] = json.dumps(result, ensure_ascii=True)

        return SPMWorkflowExecution(artifacts=artifacts, tool_outputs=outputs, metrics=_execution_metrics(artifacts, outputs))


def extract_mcp_payload(result: Any) -> Any:
    structured = getattr(result, "structuredContent", None) or getattr(result, "structured_content", None)
    if structured is not None:
        return structured

    content = getattr(result, "content", result)
    if isinstance(content, list):
        parts = []
        for item in content:
            text = getattr(item, "text", None)
            if text is not None:
                parts.append(text)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        content = "\n".join(parts)

    if isinstance(content, str):
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return content
    return content


def _coerce_tool_result(tool_name: str, result: Any, arguments: dict[str, Any]) -> dict[str, Any]:
    if isinstance(result, dict):
        return result
    if isinstance(result, str):
        try:
            decoded = json.loads(result)
        except json.JSONDecodeError:
            decoded = None
        if isinstance(decoded, dict):
            return decoded
        preview = result[:500].replace("\n", " ")
        raise RuntimeError(
            f"{tool_name} returned a non-JSON string instead of a structured result. "
            f"This usually means the tool rejected the arguments. Arguments keys: {sorted(arguments)}. "
            f"Response preview: {preview}"
        )
    raise TypeError(f"Expected dict from {tool_name}, got {type(result).__name__}")


def _resolve_arguments(
    step: SPMAnalysisStep,
    *,
    spm_image_json: str,
    last_image_json: str | None,
    last_mask_json: str | None,
) -> dict[str, Any]:
    arguments: dict[str, Any] = {}
    for key, value in step.arguments.items():
        if value == "$spm_json":
            arguments[key] = spm_image_json
        elif value == "$last_image_json":
            if last_image_json is None:
                raise ValueError(f"{step.tool_name} requested image_json before an image-producing step.")
            arguments[key] = last_image_json
        elif value == "$last_mask_json":
            if last_mask_json is None:
                raise ValueError(f"{step.tool_name} requested mask_json before a mask-producing step.")
            arguments[key] = last_mask_json
        else:
            arguments[key] = value
    return _clean_tool_arguments(step.tool_name, arguments)


def _clean_tool_arguments(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    allowed = _TOOL_ARGUMENT_KEYS.get(tool_name)
    cleaned = {key: value for key, value in arguments.items() if value is not None}
    if allowed is None:
        return cleaned
    return {key: value for key, value in cleaned.items() if key in allowed}


_TOOL_ARGUMENT_KEYS: dict[str, set[str]] = {
    "inspect_spm_channels": {"spm_json"},
    "normalize_spm_channel": {
        "spm_json",
        "channel",
        "method",
        "lower_percentile",
        "upper_percentile",
    },
    "filter_spm_image": {
        "image_json",
        "method",
        "size",
        "sigma",
    },
    "compute_spm_edges": {
        "image_json",
        "method",
        "sigma",
        "low_threshold",
        "high_threshold",
    },
    "segment_spm_regions": {
        "image_json",
        "threshold_method",
        "percentile",
        "std_factor",
        "min_component_pixels",
    },
    "morphology_spm_mask": {
        "mask_json",
        "operation",
        "radius",
        "min_component_pixels",
    },
    "measure_spm_components": {
        "spm_json",
        "mask_json",
        "measure_channels",
    },
    "compare_spm_channels": {
        "spm_json",
        "mask_json",
        "channels",
    },
}


def _execution_metrics(artifacts: dict[str, str], outputs: list[dict[str, Any]]) -> dict[str, Any]:
    metrics: dict[str, Any] = {"tool_count": len(outputs)}
    mask_json = artifacts.get("mask_json")
    if mask_json:
        mask = SPMMask.from_json(mask_json)
        active = _active_pixels(mask)
        total = mask.shape[0] * mask.shape[1]
        metrics["mask_pixels"] = active
        metrics["mask_fraction"] = active / total if total else 0.0
        metrics["mask_shape"] = list(mask.shape)
    components_json = artifacts.get("components_json")
    if components_json:
        table = json.loads(components_json)
        metrics["component_count"] = len(table.get("components", []))
    return metrics


def _active_pixels(mask: SPMMask) -> int:
    return sum(1 for row in mask.mask for value in row if value)


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _mcp_tool_to_dict(tool: Any) -> dict[str, Any]:
    schema = (
        getattr(tool, "inputSchema", None)
        or getattr(tool, "input_schema", None)
        or getattr(tool, "parameters", None)
        or {}
    )
    if hasattr(schema, "model_dump"):
        schema = schema.model_dump()
    return {
        "name": str(getattr(tool, "name", "")),
        "description": str(getattr(tool, "description", "") or ""),
        "input_schema": schema,
    }


def _static_processing_tools() -> list[dict[str, Any]]:
    return [
        {
            "name": "inspect_spm_channels",
            "description": "Inspect available SPM channels, units, value ranges, and metadata keys.",
            "input_schema": {"type": "object", "required": ["spm_json"]},
        },
        {
            "name": "normalize_spm_channel",
            "description": "Normalize a selected SPM channel before filtering or segmentation.",
            "input_schema": {"type": "object", "required": ["spm_json", "channel"]},
        },
        {
            "name": "filter_spm_image",
            "description": "Filter a processed SPM image with median, mean, gaussian, line correction, or plane subtraction.",
            "input_schema": {"type": "object", "required": ["image_json"]},
        },
        {
            "name": "compute_spm_edges",
            "description": "Compute edge strength with gradient, laplace, canny_simple, or optional canny_skimage.",
            "input_schema": {"type": "object", "required": ["image_json"]},
        },
        {
            "name": "segment_spm_regions",
            "description": "Threshold a processed image and remove small connected components.",
            "input_schema": {"type": "object", "required": ["image_json"]},
        },
        {
            "name": "morphology_spm_mask",
            "description": "Refine an SPM mask with morphology operations.",
            "input_schema": {"type": "object", "required": ["mask_json", "operation"]},
        },
        {
            "name": "measure_spm_components",
            "description": "Measure connected components and per-channel means.",
            "input_schema": {"type": "object", "required": ["spm_json", "mask_json"]},
        },
        {
            "name": "compare_spm_channels",
            "description": "Compare mean signal inside and outside a mask for selected channels.",
            "input_schema": {"type": "object", "required": ["spm_json", "mask_json", "channels"]},
        },
    ]
