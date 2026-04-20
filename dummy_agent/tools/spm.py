from __future__ import annotations

from typing import Any

from dummy_agent.scifireaders_mcp import SciFiReadersMCPConfig, read_spm_via_scifireaders_mcp
from dummy_agent.spm import SPMImage, analyze_spm_image, load_spm_image
from dummy_agent.tools.base import BaseTool, ToolResult


class SPMImportTool(BaseTool):
    name = "import_spm_image"
    description = "Import an SPM image from a local file using CSV/TXT fallback or SciFiReaders when available."
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to an SPM image or numeric CSV/TXT grid."},
            "channel": {"type": "string", "default": "height"},
        },
        "required": ["path"],
    }

    def run(self, **kwargs: Any) -> ToolResult:
        spm_image = load_spm_image(str(kwargs["path"]), channel=str(kwargs.get("channel", "height")))
        rows, cols = spm_image.shape
        return ToolResult(
            content=spm_image.to_json(),
            data={
                "shape": [rows, cols],
                "source": spm_image.source,
                "channel": spm_image.channel,
                "channels": spm_image.channel_names,
                "metadata": spm_image.metadata,
                "original_metadata": spm_image.original_metadata,
            },
        )


class SPMAnalysisTool(BaseTool):
    name = "analyze_spm_image"
    description = "Segment an imported SPM image into high-gradient boundary candidates."
    parameters = {
        "type": "object",
        "properties": {
            "image_json": {"type": "string", "description": "JSON payload returned by import_spm_image."},
            "channel": {"type": "string", "description": "Optional channel to analyze, such as height or amplitude."},
            "gradient_sigma": {"type": "number", "default": 1.0},
            "min_component_pixels": {"type": "integer", "default": 2},
        },
        "required": ["image_json"],
    }

    def run(self, **kwargs: Any) -> ToolResult:
        spm_image = SPMImage.from_json(str(kwargs["image_json"]))
        analysis = analyze_spm_image(
            spm_image,
            channel=kwargs.get("channel"),
            gradient_sigma=float(kwargs.get("gradient_sigma", 1.0)),
            min_component_pixels=int(kwargs.get("min_component_pixels", 2)),
        )
        return ToolResult(content=analysis.summary(), data=analysis.to_json())


class SciFiReadersMCPImportTool(BaseTool):
    name = "import_spm_image"
    description = "Import an SPM image through the SciFiReaders MCP read_scifireaders_file tool."
    parameters = {
        "type": "object",
        "properties": {
            "file_path": {"type": "string", "description": "Path to a scientific file supported by SciFiReaders."},
            "channel": {"type": "string", "description": "Optional dataset/channel selector such as height or phase."},
        },
        "required": ["file_path"],
    }

    def __init__(
        self,
        config: SciFiReadersMCPConfig | None = None,
        call_tool=None,
    ) -> None:
        self.config = config
        self.call_tool = call_tool

    def run(self, **kwargs: Any) -> ToolResult:
        spm_image = read_spm_via_scifireaders_mcp(
            kwargs["file_path"],
            channel=kwargs.get("channel"),
            config=self.config,
            call_tool=self.call_tool,
        )
        rows, cols = spm_image.shape
        return ToolResult(
            content=spm_image.to_json(),
            data={
                "shape": [rows, cols],
                "source": spm_image.source,
                "channel": spm_image.channel,
                "channels": spm_image.channel_names,
                "metadata": spm_image.metadata,
                "original_metadata": spm_image.original_metadata,
            },
        )
