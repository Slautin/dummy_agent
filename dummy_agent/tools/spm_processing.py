from __future__ import annotations

import json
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
from dummy_agent.tools.base import BaseTool, ToolResult


class InspectSPMChannelsTool(BaseTool):
    name = "inspect_spm_channels"
    description = "Inspect available SPM channels, units, shape, value range, metadata keys, and original metadata keys."
    parameters = {
        "type": "object",
        "properties": {"spm_json": {"type": "string", "description": "SPMImage JSON payload."}},
        "required": ["spm_json"],
    }

    def run(self, **kwargs: Any) -> ToolResult:
        spm_image = SPMImage.from_json(str(kwargs["spm_json"]))
        summary = inspect_spm_channels(spm_image)
        return ToolResult(content=json.dumps(summary, ensure_ascii=True), data=summary)


class NormalizeSPMChannelTool(BaseTool):
    name = "normalize_spm_channel"
    description = "Normalize a selected SPM channel before filtering or segmentation."
    parameters = {
        "type": "object",
        "properties": {
            "spm_json": {"type": "string"},
            "channel": {"type": "string"},
            "method": {"type": "string", "enum": ["robust_percentile", "minmax", "zscore", "zero_center", "absolute"], "default": "robust_percentile"},
            "lower_percentile": {"type": "number", "default": 1.0},
            "upper_percentile": {"type": "number", "default": 99.0},
        },
        "required": ["spm_json", "channel"],
    }

    def run(self, **kwargs: Any) -> ToolResult:
        image = normalize_spm_channel(
            SPMImage.from_json(str(kwargs["spm_json"])),
            channel=str(kwargs["channel"]),
            method=str(kwargs.get("method", "robust_percentile")),
            lower_percentile=float(kwargs.get("lower_percentile", 1.0)),
            upper_percentile=float(kwargs.get("upper_percentile", 99.0)),
        )
        return ToolResult(content=image.to_json(), data={"shape": list(image.shape), "history": image.operation_history})


class FilterSPMImageTool(BaseTool):
    name = "filter_spm_image"
    description = "Filter a processed SPM image using median, mean, gaussian, line correction, or plane subtraction."
    parameters = {
        "type": "object",
        "properties": {
            "image_json": {"type": "string"},
            "method": {
                "type": "string",
                "enum": ["median", "mean", "gaussian", "line_median_subtract", "line_mean_subtract", "plane_subtract"],
                "default": "median",
            },
            "size": {"type": "integer", "default": 3},
            "sigma": {"type": "number", "default": 1.0},
        },
        "required": ["image_json"],
    }

    def run(self, **kwargs: Any) -> ToolResult:
        image = filter_spm_image(
            ProcessedSPMImage.from_json(str(kwargs["image_json"])),
            method=str(kwargs.get("method", "median")),
            size=int(kwargs.get("size", 3)),
            sigma=float(kwargs.get("sigma", 1.0)),
        )
        return ToolResult(content=image.to_json(), data={"shape": list(image.shape), "history": image.operation_history})


class ComputeSPMEdgesTool(BaseTool):
    name = "compute_spm_edges"
    description = "Compute an SPM edge-strength image using gradient, laplace, simple Canny-style thresholding, or optional scikit-image Canny."
    parameters = {
        "type": "object",
        "properties": {
            "image_json": {"type": "string"},
            "method": {
                "type": "string",
                "enum": ["gradient_magnitude", "sobel", "scharr", "laplace", "canny_simple", "canny_skimage"],
                "default": "gradient_magnitude",
            },
            "sigma": {"type": "number", "default": 1.0},
            "low_threshold": {"type": "number"},
            "high_threshold": {"type": "number"},
        },
        "required": ["image_json"],
    }

    def run(self, **kwargs: Any) -> ToolResult:
        image = compute_spm_edges(
            ProcessedSPMImage.from_json(str(kwargs["image_json"])),
            method=str(kwargs.get("method", "gradient_magnitude")),
            sigma=float(kwargs.get("sigma", 1.0)),
            low_threshold=_optional_float(kwargs.get("low_threshold")),
            high_threshold=_optional_float(kwargs.get("high_threshold")),
        )
        return ToolResult(content=image.to_json(), data={"shape": list(image.shape), "history": image.operation_history})


class SegmentSPMRegionsTool(BaseTool):
    name = "segment_spm_regions"
    description = "Threshold and clean an edge or processed SPM image into connected candidate boundary regions."
    parameters = {
        "type": "object",
        "properties": {
            "image_json": {"type": "string"},
            "threshold_method": {"type": "string", "enum": ["percentile", "mean_std", "otsu"], "default": "percentile"},
            "percentile": {"type": "number", "default": 95.0},
            "std_factor": {"type": "number", "default": 1.0},
            "min_component_pixels": {"type": "integer", "default": 10},
        },
        "required": ["image_json"],
    }

    def run(self, **kwargs: Any) -> ToolResult:
        mask = segment_spm_regions(
            ProcessedSPMImage.from_json(str(kwargs["image_json"])),
            threshold_method=str(kwargs.get("threshold_method", "percentile")),
            percentile=float(kwargs.get("percentile", 95.0)),
            std_factor=float(kwargs.get("std_factor", 1.0)),
            min_component_pixels=int(kwargs.get("min_component_pixels", 10)),
        )
        active_pixels = sum(1 for row in mask.mask for value in row if value)
        return ToolResult(
            content=mask.to_json(),
            data={"shape": list(mask.shape), "active_pixels": active_pixels, "parameters": mask.parameters},
        )


class MorphologySPMMaskTool(BaseTool):
    name = "morphology_spm_mask"
    description = "Refine an SPM mask with morphology: dilate, erode, open, close, fill holes, remove small objects, or skeletonize."
    parameters = {
        "type": "object",
        "properties": {
            "mask_json": {"type": "string"},
            "operation": {
                "type": "string",
                "enum": ["dilate", "erode", "open", "close", "fill_holes", "remove_small_objects", "skeletonize_simple"],
            },
            "radius": {"type": "integer", "default": 1},
            "min_component_pixels": {"type": "integer", "default": 10},
        },
        "required": ["mask_json", "operation"],
    }

    def run(self, **kwargs: Any) -> ToolResult:
        mask = morphology_spm_mask(
            SPMMask.from_json(str(kwargs["mask_json"])),
            operation=str(kwargs["operation"]),
            radius=int(kwargs.get("radius", 1)),
            min_component_pixels=int(kwargs.get("min_component_pixels", 10)),
        )
        active_pixels = sum(1 for row in mask.mask for value in row if value)
        return ToolResult(
            content=mask.to_json(),
            data={"shape": list(mask.shape), "active_pixels": active_pixels, "parameters": mask.parameters},
        )


class MeasureSPMComponentsTool(BaseTool):
    name = "measure_spm_components"
    description = "Measure connected candidate regions and compute per-channel mean values."
    parameters = {
        "type": "object",
        "properties": {
            "spm_json": {"type": "string"},
            "mask_json": {"type": "string"},
            "measure_channels": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["spm_json", "mask_json"],
    }

    def run(self, **kwargs: Any) -> ToolResult:
        table = measure_spm_components(
            SPMImage.from_json(str(kwargs["spm_json"])),
            SPMMask.from_json(str(kwargs["mask_json"])),
            measure_channels=list(kwargs.get("measure_channels") or []),
        )
        return ToolResult(content=table.to_json(), data={"component_count": len(table.components), "notes": table.notes})


class CompareSPMChannelsTool(BaseTool):
    name = "compare_spm_channels"
    description = "Compare mean signal inside and outside a mask for selected SPM channels."
    parameters = {
        "type": "object",
        "properties": {
            "spm_json": {"type": "string"},
            "mask_json": {"type": "string"},
            "channels": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["spm_json", "mask_json", "channels"],
    }

    def run(self, **kwargs: Any) -> ToolResult:
        comparison = compare_spm_channels(
            SPMImage.from_json(str(kwargs["spm_json"])),
            SPMMask.from_json(str(kwargs["mask_json"])),
            channels=list(kwargs["channels"]),
        )
        return ToolResult(content=json.dumps(comparison, ensure_ascii=True), data=comparison)


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)
