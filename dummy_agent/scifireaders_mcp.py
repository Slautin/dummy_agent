from __future__ import annotations

import asyncio
import json
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from dummy_agent.spm import ChannelNotFoundError, SPMChannel, SPMImage

MCPCall = Callable[[str, dict[str, Any]], Any]


@dataclass(frozen=True)
class SciFiReadersMCPConfig:
    command: str
    args: list[str] = field(default_factory=list)
    tool_name: str = "read_scifireaders_file"
    return_mode: str = "data"

    @classmethod
    def from_env(cls) -> SciFiReadersMCPConfig:
        import os

        command = os.getenv("SCIFIREADERS_MCP_COMMAND", "scifireaders-mcp")
        args = shlex.split(os.getenv("SCIFIREADERS_MCP_ARGS", ""))
        return cls(
            command=command,
            args=args,
            tool_name=os.getenv("SCIFIREADERS_MCP_TOOL", "read_scifireaders_file"),
            return_mode=os.getenv("SCIFIREADERS_MCP_RETURN_MODE", "data"),
        )


def read_spm_via_scifireaders_mcp(
    file_path: str | Path,
    *,
    channel: str | None = None,
    config: SciFiReadersMCPConfig | None = None,
    call_tool: MCPCall | None = None,
) -> SPMImage:
    config = config or SciFiReadersMCPConfig.from_env()
    tool_args = {"file_path": str(file_path), "return_mode": config.return_mode}
    payload = call_tool(config.tool_name, tool_args) if call_tool else _call_mcp_tool_sync(config, tool_args)
    return spm_image_from_scifireaders_payload(payload, source=str(file_path), channel=channel)


def spm_image_from_scifireaders_payload(payload: Any, *, source: str, channel: str | None = None) -> SPMImage:
    payload = _normalize_scifireaders_payload(payload)
    if not isinstance(payload, dict):
        raise TypeError(f"SciFiReaders MCP payload must be a dictionary, got {type(payload)!r}")

    datasets = _find_datasets(payload)
    if not datasets:
        output_path = payload.get("output_file_path")
        if output_path:
            raise ValueError(
                "SciFiReaders MCP returned only an output file path. "
                "Use return_mode='data' or return_mode='both' for inline analysis."
            )
        raise ValueError(
            "SciFiReaders MCP payload does not contain datasets. "
            f"Payload shape: {describe_scifireaders_payload(payload)}"
        )

    channels = _channels_from_datasets(datasets)
    if not channels:
        raise ValueError("SciFiReaders MCP payload contains no 2D image channels.")

    selected_name = _select_channel_name(channels, channel)

    metadata = {
        "source_transport": "scifireaders_mcp",
        "primary_channel": selected_name,
        "channel_names": list(channels),
        "selected_reader": payload.get("selected_reader"),
        "matched_readers": payload.get("matched_readers", []),
        "dataset_count": payload.get("dataset_count"),
    }
    original_metadata = {
        name: channel_data.original_metadata
        for name, channel_data in channels.items()
        if channel_data.original_metadata
    }
    return SPMImage.from_channels(
        source=source,
        channels=channels,
        primary_channel=selected_name,
        metadata=metadata,
        original_metadata=original_metadata,
    )


def describe_scifireaders_payload(payload: Any, *, max_depth: int = 3) -> str:
    """Return a compact description of a SciFiReaders MCP payload shape."""

    payload = _decode_payload(payload)
    return _shape(payload, max_depth=max_depth)


def _channels_from_datasets(datasets: Any) -> dict[str, SPMChannel]:
    if isinstance(datasets, list):
        datasets = {f"Channel_{index:03d}": item for index, item in enumerate(datasets)}
    if not isinstance(datasets, dict):
        raise TypeError(f"Expected datasets to be a dict or list, got {type(datasets)!r}")

    channels: dict[str, SPMChannel] = {}
    for dataset_name, dataset in datasets.items():
        if not isinstance(dataset, dict):
            continue
        data = dataset.get("data")
        if data is None:
            continue
        try:
            image = _coerce_2d_float_grid(data)
        except ValueError:
            continue
        name = str(dataset.get("title", dataset_name))
        channels[name] = SPMChannel(
            name = name,
            data=image,
            units=str(dataset.get("units", "a.u.")),
            quantity=str(dataset.get("quantity", "")),
            title=str(dataset.get("title", name)),
            data_type=str(dataset.get("data_type", "")),
            dimensions=list(dataset.get("dimensions", [])),
            metadata=dict(dataset.get("metadata", {})),
            original_metadata=dict(dataset.get("original_metadata", {})),
        )
    return channels


def _select_channel_name(channels: dict[str, SPMChannel], channel: str | None) -> str:
    if not channels:
        raise ValueError("SciFiReaders MCP payload contains no usable channels.")
    if channel:
        channel_lower = channel.lower()
        for name, dataset in channels.items():
            haystack = " ".join([name, dataset.name, dataset.title, dataset.quantity]).lower()
            if channel_lower in haystack:
                return name
        raise ChannelNotFoundError(channel, list(channels))
    return next(iter(channels))


async def list_scifireaders_mcp_tools(config: SciFiReadersMCPConfig) -> list[str]:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    server = StdioServerParameters(command=config.command, args=config.args)
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            return [tool.name for tool in tools.tools]


def _call_mcp_tool_sync(config: SciFiReadersMCPConfig, tool_args: dict[str, Any]) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_call_mcp_tool(config, tool_args))
    raise RuntimeError("Cannot run synchronous SciFiReaders MCP import inside an active event loop.")


async def _call_mcp_tool(config: SciFiReadersMCPConfig, tool_args: dict[str, Any]) -> Any:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    server = StdioServerParameters(command=config.command, args=config.args)
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(config.tool_name, tool_args)
            return _extract_mcp_payload(result)


def _extract_mcp_payload(result: Any) -> Any:
    structured = getattr(result, "structuredContent", None) or getattr(result, "structured_content", None)
    if structured is not None:
        return _normalize_scifireaders_payload(structured)

    content = getattr(result, "content", result)
    if isinstance(content, list):
        text_parts: list[str] = []
        for item in content:
            if hasattr(item, "text"):
                text_parts.append(str(item.text))
            elif isinstance(item, dict) and "text" in item:
                text_parts.append(str(item["text"]))
            else:
                text_parts.append(str(item))
        content = "\n".join(text_parts)
    return _normalize_scifireaders_payload(content)


def _normalize_scifireaders_payload(payload: Any) -> Any:
    payload = _decode_payload(payload)
    for _ in range(8):
        if isinstance(payload, str):
            decoded = _decode_payload(payload)
            if decoded is payload:
                return payload
            payload = decoded
            continue
        if isinstance(payload, dict):
            if "error" in payload:
                raise ValueError(f"SciFiReaders MCP returned an error: {payload['error']}")
            if "datasets" in payload or "output_file_path" in payload:
                return payload
            wrapped = _single_payload_value(payload)
            if wrapped is not None:
                payload = wrapped
                continue
        return payload
    return payload


def _single_payload_value(payload: dict[str, Any]) -> Any | None:
    wrapper_keys = (
        "result",
        "data",
        "payload",
        "response",
        "content",
        "text",
        "structuredContent",
        "structured_content",
    )
    for key in wrapper_keys:
        if key in payload:
            return payload[key]
    return None


def _find_datasets(payload: dict[str, Any]) -> Any:
    if "datasets" in payload:
        return payload["datasets"]
    if "dataset" in payload:
        return payload["dataset"]
    for key in ("data", "result", "payload"):
        value = payload.get(key)
        value = _decode_payload(value)
        if isinstance(value, dict) and ("datasets" in value or "dataset" in value):
            return value.get("datasets", value.get("dataset"))
    return None


def _decode_payload(payload: Any) -> Any:
    if isinstance(payload, str):
        try:
            return json.loads(payload)
        except json.JSONDecodeError:
            return payload
    return payload


def _shape(value: Any, *, max_depth: int, depth: int = 0) -> str:
    if depth >= max_depth:
        return type(value).__name__
    if isinstance(value, dict):
        parts = []
        for key, item in list(value.items())[:10]:
            parts.append(f"{key}: {_shape(item, max_depth=max_depth, depth=depth + 1)}")
        suffix = ", ..." if len(value) > 10 else ""
        return "{" + ", ".join(parts) + suffix + "}"
    if isinstance(value, list):
        if not value:
            return "list[0]"
        return f"list[{len(value)}]({_shape(value[0], max_depth=max_depth, depth=depth + 1)})"
    return type(value).__name__


def _select_dataset(datasets: Any, channel: str | None) -> tuple[str, dict[str, Any]]:
    if isinstance(datasets, list):
        datasets = {f"Channel_{index:03d}": item for index, item in enumerate(datasets)}
    if not isinstance(datasets, dict):
        raise TypeError(f"Expected datasets to be a dict or list, got {type(datasets)!r}")

    if channel:
        channel_lower = channel.lower()
        for name, dataset in datasets.items():
            haystack = " ".join(
                str(value)
                for value in [
                    name,
                    dataset.get("title", "") if isinstance(dataset, dict) else "",
                    dataset.get("quantity", "") if isinstance(dataset, dict) else "",
                ]
            ).lower()
            if channel_lower in haystack:
                return str(name), dataset

    for name, dataset in datasets.items():
        if isinstance(dataset, dict) and _looks_2d(dataset.get("data")):
            return str(name), dataset
    for name, dataset in datasets.items():
        if isinstance(dataset, dict):
            return str(name), dataset
    raise ValueError("SciFiReaders MCP payload contains no usable dataset dictionaries.")


def _looks_2d(data: Any) -> bool:
    return isinstance(data, list) and bool(data) and isinstance(data[0], list)


def _coerce_2d_float_grid(data: Any) -> list[list[float]]:
    if not isinstance(data, list) or not data:
        raise ValueError("SPM dataset data must be a non-empty array-like list.")

    if isinstance(data[0], list) and data and data[0] and isinstance(data[0][0], list):
        # For simple prototyping, use the first plane from stacks / spectral images.
        data = data[0]

    if not _looks_2d(data):
        raise ValueError("SPM dataset data must be 2D, or a stack where the first item is 2D.")
    return [[float(value) for value in row] for row in data]
