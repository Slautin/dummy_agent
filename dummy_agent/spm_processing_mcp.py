from __future__ import annotations

from typing import Any

from dummy_agent.spm import SPMImage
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

try:  # pragma: no cover - optional runtime dependency
    from mcp.server.fastmcp import FastMCP
except ImportError:  # pragma: no cover - optional runtime dependency
    FastMCP = None


def create_mcp_server(server_name: str = "spm-processing") -> Any:
    if FastMCP is None:  # pragma: no cover - optional runtime dependency
        raise ImportError("The 'mcp' package is required to create the SPM processing MCP server.")

    server = FastMCP(server_name)

    @server.tool(
        name="inspect_spm_channels",
        title="Inspect SPM channels",
        description="Inspect available SPM channels, units, value ranges, and metadata keys.",
    )
    def inspect_spm_channels_tool(spm_json: str) -> dict[str, Any]:
        return inspect_spm_channels(SPMImage.from_json(spm_json))

    @server.tool(
        name="normalize_spm_channel",
        title="Normalize SPM channel",
        description="Normalize a selected SPM channel before filtering or segmentation.",
    )
    def normalize_spm_channel_tool(
        spm_json: str,
        channel: str,
        method: str = "robust_percentile",
        lower_percentile: float = 1.0,
        upper_percentile: float = 99.0,
    ) -> dict[str, Any]:
        image = normalize_spm_channel(
            SPMImage.from_json(spm_json),
            channel=channel,
            method=method,
            lower_percentile=lower_percentile,
            upper_percentile=upper_percentile,
        )
        return {"image_json": image.to_json(), "shape": list(image.shape), "history": image.operation_history}

    @server.tool(
        name="filter_spm_image",
        title="Filter SPM image",
        description="Filter a processed SPM image with median, mean, gaussian, line correction, or plane subtraction.",
    )
    def filter_spm_image_tool(image_json: str, method: str = "median", size: int = 3, sigma: float = 1.0) -> dict[str, Any]:
        image = filter_spm_image(
            ProcessedSPMImage.from_json(image_json),
            method=method,
            size=size,
            sigma=sigma,
        )
        return {"image_json": image.to_json(), "shape": list(image.shape), "history": image.operation_history}

    @server.tool(
        name="compute_spm_edges",
        title="Compute SPM edges",
        description="Compute edge strength with gradient, laplace, canny_simple, or optional canny_skimage.",
    )
    def compute_spm_edges_tool(
        image_json: str,
        method: str = "gradient_magnitude",
        sigma: float = 1.0,
        low_threshold: float | None = None,
        high_threshold: float | None = None,
    ) -> dict[str, Any]:
        image = compute_spm_edges(
            ProcessedSPMImage.from_json(image_json),
            method=method,
            sigma=sigma,
            low_threshold=low_threshold,
            high_threshold=high_threshold,
        )
        return {"image_json": image.to_json(), "shape": list(image.shape), "history": image.operation_history}

    @server.tool(
        name="segment_spm_regions",
        title="Segment SPM regions",
        description="Threshold a processed image and remove small connected components.",
    )
    def segment_spm_regions_tool(
        image_json: str,
        threshold_method: str = "percentile",
        percentile: float = 95.0,
        std_factor: float = 1.0,
        min_component_pixels: int = 10,
    ) -> dict[str, Any]:
        mask = segment_spm_regions(
            ProcessedSPMImage.from_json(image_json),
            threshold_method=threshold_method,
            percentile=percentile,
            std_factor=std_factor,
            min_component_pixels=min_component_pixels,
        )
        return {
            "mask_json": mask.to_json(),
            "shape": list(mask.shape),
            "active_pixels": _active_pixels(mask),
            "parameters": mask.parameters,
        }

    @server.tool(
        name="morphology_spm_mask",
        title="Morphology SPM mask",
        description="Refine an SPM mask with morphology operations.",
    )
    def morphology_spm_mask_tool(
        mask_json: str,
        operation: str,
        radius: int = 1,
        min_component_pixels: int = 10,
    ) -> dict[str, Any]:
        mask = morphology_spm_mask(
            SPMMask.from_json(mask_json),
            operation=operation,
            radius=radius,
            min_component_pixels=min_component_pixels,
        )
        return {
            "mask_json": mask.to_json(),
            "shape": list(mask.shape),
            "active_pixels": _active_pixels(mask),
            "parameters": mask.parameters,
        }

    @server.tool(
        name="measure_spm_components",
        title="Measure SPM components",
        description="Measure connected components and per-channel means.",
    )
    def measure_spm_components_tool(
        spm_json: str,
        mask_json: str,
        measure_channels: list[str] | None = None,
    ) -> dict[str, Any]:
        table = measure_spm_components(
            SPMImage.from_json(spm_json),
            SPMMask.from_json(mask_json),
            measure_channels=measure_channels or [],
        )
        return {"components_json": table.to_json(), "component_count": len(table.components), "notes": table.notes}

    @server.tool(
        name="compare_spm_channels",
        title="Compare SPM channels",
        description="Compare mean signal inside and outside a mask for selected channels.",
    )
    def compare_spm_channels_tool(spm_json: str, mask_json: str, channels: list[str]) -> dict[str, Any]:
        return compare_spm_channels(SPMImage.from_json(spm_json), SPMMask.from_json(mask_json), channels=channels)

    return server


def _active_pixels(mask: SPMMask) -> int:
    return sum(1 for row in mask.mask for value in row if value)


if FastMCP is not None:  # pragma: no cover - optional runtime dependency
    mcp = create_mcp_server()
else:  # pragma: no cover - optional runtime dependency
    mcp = None


def main() -> None:
    if mcp is None:  # pragma: no cover - optional runtime dependency
        raise ImportError("Install the 'mcp' package to run the SPM processing MCP server.")
    try:
        mcp.run(transport="stdio")
    except TypeError:  # pragma: no cover - compatibility with older MCP releases
        mcp.run()


__all__ = ["create_mcp_server", "main"]
