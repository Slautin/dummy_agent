from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any

from dummy_agent.spm import SPMImage, _validate_image, gradient_magnitude


@dataclass(frozen=True)
class ProcessedSPMImage:
    data: list[list[float]]
    source: str
    source_channel: str
    units: str = "normalized"
    operation_history: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.data), len(self.data[0]) if self.data else 0)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=True)

    @classmethod
    def from_json(cls, payload: str) -> ProcessedSPMImage:
        data = json.loads(payload)
        return cls(
            data=_validate_image([[float(value) for value in row] for row in data["data"]]),
            source=str(data.get("source", "")),
            source_channel=str(data.get("source_channel", "")),
            units=str(data.get("units", "normalized")),
            operation_history=list(data.get("operation_history", [])),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True)
class SPMMask:
    mask: list[list[int]]
    source: str
    source_channel: str
    method: str
    parameters: dict[str, Any]
    operation_history: list[dict[str, Any]] = field(default_factory=list)

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.mask), len(self.mask[0]) if self.mask else 0)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=True)

    @classmethod
    def from_json(cls, payload: str) -> SPMMask:
        data = json.loads(payload)
        return cls(
            mask=[[int(value) for value in row] for row in data["mask"]],
            source=str(data.get("source", "")),
            source_channel=str(data.get("source_channel", "")),
            method=str(data.get("method", "")),
            parameters=dict(data.get("parameters", {})),
            operation_history=list(data.get("operation_history", [])),
        )


@dataclass(frozen=True)
class SPMComponent:
    label: int
    area_pixels: int
    centroid: tuple[float, float]
    bbox: tuple[int, int, int, int]
    orientation_deg: float | None
    eccentricity: float | None
    mean_values: dict[str, float]
    classification_hint: str


@dataclass(frozen=True)
class SPMComponentTable:
    source: str
    source_channel: str
    components: list[SPMComponent]
    notes: list[str] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=True)

    @classmethod
    def from_json(cls, payload: str) -> SPMComponentTable:
        data = json.loads(payload)
        return cls(
            source=str(data.get("source", "")),
            source_channel=str(data.get("source_channel", "")),
            components=[
                SPMComponent(
                    label=int(component["label"]),
                    area_pixels=int(component["area_pixels"]),
                    centroid=(float(component["centroid"][0]), float(component["centroid"][1])),
                    bbox=tuple(int(value) for value in component["bbox"]),
                    orientation_deg=_optional_float(component.get("orientation_deg")),
                    eccentricity=_optional_float(component.get("eccentricity")),
                    mean_values={str(key): float(value) for key, value in component.get("mean_values", {}).items()},
                    classification_hint=str(component.get("classification_hint", "")),
                )
                for component in data.get("components", [])
            ],
            notes=list(data.get("notes", [])),
        )


def inspect_spm_channels(spm_image: SPMImage) -> dict[str, Any]:
    channels = []
    for name, channel in spm_image.channels.items():
        values = _flatten(channel.data)
        channels.append(
            {
                "name": name,
                "shape": list(channel.shape),
                "units": channel.units,
                "quantity": channel.quantity,
                "title": channel.title,
                "data_type": channel.data_type,
                "min": min(values),
                "max": max(values),
                "mean": _mean(values),
                "std": _std(values),
                "metadata_keys": sorted(channel.metadata.keys()),
                "original_metadata_keys": sorted(channel.original_metadata.keys()),
            }
        )
    return {
        "source": spm_image.source,
        "primary_channel": spm_image.channel,
        "channel_count": len(channels),
        "channels": channels,
        "metadata": spm_image.metadata,
        "original_metadata_keys": sorted(spm_image.original_metadata.keys()),
    }


def normalize_spm_channel(
    spm_image: SPMImage,
    *,
    channel: str,
    method: str = "robust_percentile",
    lower_percentile: float = 1.0,
    upper_percentile: float = 99.0,
) -> ProcessedSPMImage:
    spm_channel = spm_image.get_channel(channel)
    image = _validate_image(spm_channel.data)
    values = _flatten(image)

    if method == "minmax":
        low, high = min(values), max(values)
        normalized = _scale(image, low, high)
    elif method == "robust_percentile":
        low = _percentile(values, lower_percentile)
        high = _percentile(values, upper_percentile)
        normalized = _scale(image, low, high)
    elif method == "zscore":
        mean = _mean(values)
        std = _std(values) or 1.0
        normalized = [[(value - mean) / std for value in row] for row in image]
        low, high = mean, std
    elif method == "zero_center":
        mean = _mean(values)
        normalized = [[value - mean for value in row] for row in image]
        low, high = mean, mean
    elif method == "absolute":
        normalized = [[abs(value) for value in row] for row in image]
        low, high = 0.0, max(_flatten(normalized))
    else:
        raise ValueError(f"Unknown normalization method: {method}")

    return ProcessedSPMImage(
        data=normalized,
        source=spm_image.source,
        source_channel=spm_channel.name,
        units="normalized" if method in {"minmax", "robust_percentile", "zscore"} else spm_channel.units,
        operation_history=[
            {
                "operation": "normalize",
                "method": method,
                "channel": spm_channel.name,
                "lower_percentile": lower_percentile,
                "upper_percentile": upper_percentile,
                "reference_low": low,
                "reference_high": high,
            }
        ],
        metadata={"input_units": spm_channel.units, "input_quantity": spm_channel.quantity},
    )


def filter_spm_image(
    image: ProcessedSPMImage,
    *,
    method: str = "median",
    size: int = 3,
    sigma: float = 1.0,
) -> ProcessedSPMImage:
    data = _validate_image(image.data)
    if method == "median":
        filtered = _window_filter(data, size=size, reducer=_median)
    elif method == "mean":
        filtered = _window_filter(data, size=size, reducer=_mean)
    elif method == "gaussian":
        filtered = _gaussian_blur(data, sigma=sigma)
    elif method == "line_median_subtract":
        filtered = [[value - _median(row) for value in row] for row in data]
    elif method == "line_mean_subtract":
        filtered = [[value - _mean(row) for value in row] for row in data]
    elif method == "plane_subtract":
        filtered = _plane_subtract(data)
    else:
        raise ValueError(f"Unknown filter method: {method}")

    return ProcessedSPMImage(
        data=filtered,
        source=image.source,
        source_channel=image.source_channel,
        units=image.units,
        operation_history=image.operation_history
        + [{"operation": "filter", "method": method, "size": size, "sigma": sigma}],
        metadata=dict(image.metadata),
    )


def compute_spm_edges(
    image: ProcessedSPMImage,
    *,
    method: str = "gradient_magnitude",
    sigma: float = 1.0,
    low_threshold: float | None = None,
    high_threshold: float | None = None,
) -> ProcessedSPMImage:
    data = _validate_image(image.data)
    smoothed = _gaussian_blur(data, sigma=sigma) if sigma > 0 else data

    if method in {"gradient_magnitude", "sobel", "scharr"}:
        edges = gradient_magnitude(smoothed)
    elif method == "laplace":
        edges = _laplace(smoothed)
    elif method in {"canny", "canny_simple"}:
        gradient = gradient_magnitude(smoothed)
        values = _flatten(gradient)
        high = high_threshold if high_threshold is not None else _percentile(values, 90)
        low = low_threshold if low_threshold is not None else high * 0.5
        edges = [[1.0 if value >= high else 0.5 if value >= low else 0.0 for value in row] for row in gradient]
    elif method == "canny_skimage":
        edges = _canny_skimage(smoothed, sigma=sigma, low_threshold=low_threshold, high_threshold=high_threshold)
    else:
        raise ValueError(f"Unknown edge method: {method}")

    return ProcessedSPMImage(
        data=edges,
        source=image.source,
        source_channel=image.source_channel,
        units="edge_strength",
        operation_history=image.operation_history
        + [
            {
                "operation": "compute_edges",
                "method": method,
                "sigma": sigma,
                "low_threshold": low_threshold,
                "high_threshold": high_threshold,
            }
        ],
        metadata=dict(image.metadata),
    )


def segment_spm_regions(
    image: ProcessedSPMImage,
    *,
    threshold_method: str = "percentile",
    percentile: float = 95.0,
    std_factor: float = 1.0,
    min_component_pixels: int = 10,
) -> SPMMask:
    data = _validate_image(image.data)
    values = _flatten(data)
    if threshold_method == "percentile":
        threshold = _percentile(values, percentile)
    elif threshold_method == "mean_std":
        threshold = _mean(values) + std_factor * _std(values)
    elif threshold_method == "otsu":
        threshold = _otsu_threshold(values)
    else:
        raise ValueError(f"Unknown threshold method: {threshold_method}")

    raw = [[1 if value >= threshold else 0 for value in row] for row in data]
    cleaned = _remove_small_components(raw, min_component_pixels=min_component_pixels)
    return SPMMask(
        mask=cleaned,
        source=image.source,
        source_channel=image.source_channel,
        method=threshold_method,
        parameters={
            "threshold": threshold,
            "percentile": percentile,
            "std_factor": std_factor,
            "min_component_pixels": min_component_pixels,
        },
        operation_history=image.operation_history
        + [{"operation": "segment", "threshold_method": threshold_method, "threshold": threshold}],
    )


def morphology_spm_mask(
    mask: SPMMask,
    *,
    operation: str,
    radius: int = 1,
    min_component_pixels: int = 10,
) -> SPMMask:
    data = [[1 if value else 0 for value in row] for row in mask.mask]
    if operation == "dilate":
        result = _dilate(data, radius=radius)
    elif operation == "erode":
        result = _erode(data, radius=radius)
    elif operation == "open":
        result = _dilate(_erode(data, radius=radius), radius=radius)
    elif operation == "close":
        result = _erode(_dilate(data, radius=radius), radius=radius)
    elif operation == "remove_small_objects":
        result = _remove_small_components(data, min_component_pixels=min_component_pixels)
    elif operation == "fill_holes":
        result = _fill_holes(data)
    elif operation in {"skeletonize", "skeletonize_simple"}:
        result = _skeletonize_simple(data)
    else:
        raise ValueError(f"Unknown morphology operation: {operation}")

    return SPMMask(
        mask=result,
        source=mask.source,
        source_channel=mask.source_channel,
        method=f"{mask.method}+{operation}",
        parameters={
            **mask.parameters,
            "morphology_operation": operation,
            "radius": radius,
            "min_component_pixels": min_component_pixels,
        },
        operation_history=mask.operation_history
        + [
            {
                "operation": "morphology",
                "method": operation,
                "radius": radius,
                "min_component_pixels": min_component_pixels,
            }
        ],
    )


def measure_spm_components(spm_image: SPMImage, mask: SPMMask, measure_channels: list[str] | None = None) -> SPMComponentTable:
    labels = _label_components(mask.mask)
    channels = measure_channels or [mask.source_channel]
    components: list[SPMComponent] = []
    for label, pixels in labels.items():
        row_values = [pixel[0] for pixel in pixels]
        col_values = [pixel[1] for pixel in pixels]
        mean_values: dict[str, float] = {}
        for channel_name in channels:
            channel = spm_image.get_channel(channel_name)
            vals = [channel.data[row][col] for row, col in pixels if row < channel.shape[0] and col < channel.shape[1]]
            if vals:
                mean_values[channel.name] = _mean(vals)

        orientation, eccentricity = _orientation_and_eccentricity(pixels)
        components.append(
            SPMComponent(
                label=label,
                area_pixels=len(pixels),
                centroid=(sum(row_values) / len(pixels), sum(col_values) / len(pixels)),
                bbox=(min(row_values), min(col_values), max(row_values), max(col_values)),
                orientation_deg=orientation,
                eccentricity=eccentricity,
                mean_values=mean_values,
                classification_hint=_classification_hint(pixels, orientation),
            )
        )
    return SPMComponentTable(
        source=spm_image.source,
        source_channel=mask.source_channel,
        components=components,
        notes=["Components are candidates from a prototype segmentation workflow, not confirmed physical boundaries."],
    )


def compare_spm_channels(spm_image: SPMImage, mask: SPMMask, channels: list[str]) -> dict[str, Any]:
    mask_pixels = [(r, c) for r, row in enumerate(mask.mask) for c, value in enumerate(row) if value]
    background = [(r, c) for r, row in enumerate(mask.mask) for c, value in enumerate(row) if not value]
    comparisons = []
    for channel_name in channels:
        channel = spm_image.get_channel(channel_name)
        inside = [channel.data[r][c] for r, c in mask_pixels if r < channel.shape[0] and c < channel.shape[1]]
        outside = [channel.data[r][c] for r, c in background if r < channel.shape[0] and c < channel.shape[1]]
        if not inside or not outside:
            continue
        delta = _mean(inside) - _mean(outside)
        pooled = (_std(inside) + _std(outside)) or 1.0
        comparisons.append(
            {
                "channel": channel.name,
                "inside_mean": _mean(inside),
                "outside_mean": _mean(outside),
                "delta": delta,
                "effect_size": delta / pooled,
                "units": channel.units,
            }
        )
    return {"source": spm_image.source, "mask_channel": mask.source_channel, "comparisons": comparisons}


def _flatten(image: list[list[float]]) -> list[float]:
    return [value for row in image for value in row]


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _std(values: list[float]) -> float:
    if not values:
        return 0.0
    mean = _mean(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0.0, min(100.0, percentile)) / 100.0 * (len(ordered) - 1)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return ordered[low]
    fraction = rank - low
    return ordered[low] * (1 - fraction) + ordered[high] * fraction


def _scale(image: list[list[float]], low: float, high: float) -> list[list[float]]:
    denom = high - low
    if abs(denom) < 1e-12:
        return [[0.0 for _ in row] for row in image]
    return [[max(0.0, min(1.0, (value - low) / denom)) for value in row] for row in image]


def _window_filter(data: list[list[float]], *, size: int, reducer) -> list[list[float]]:
    radius = max(1, size) // 2
    rows = len(data)
    cols = len(data[0])
    output: list[list[float]] = []
    for row in range(rows):
        out_row = []
        for col in range(cols):
            values = [
                data[r][c]
                for r in range(max(0, row - radius), min(rows, row + radius + 1))
                for c in range(max(0, col - radius), min(cols, col + radius + 1))
            ]
            out_row.append(reducer(values))
        output.append(out_row)
    return output


def _gaussian_blur(data: list[list[float]], *, sigma: float) -> list[list[float]]:
    if sigma <= 0:
        return data
    radius = max(1, int(math.ceil(2 * sigma)))
    kernel = [math.exp(-(x * x) / (2 * sigma * sigma)) for x in range(-radius, radius + 1)]
    total = sum(kernel)
    kernel = [value / total for value in kernel]
    rows = len(data)
    cols = len(data[0])
    temp = []
    for row in range(rows):
        temp_row = []
        for col in range(cols):
            temp_row.append(sum(data[row][min(cols - 1, max(0, col + k - radius))] * kernel[k] for k in range(len(kernel))))
        temp.append(temp_row)
    output = []
    for row in range(rows):
        out_row = []
        for col in range(cols):
            out_row.append(sum(temp[min(rows - 1, max(0, row + k - radius))][col] * kernel[k] for k in range(len(kernel))))
        output.append(out_row)
    return output


def _plane_subtract(data: list[list[float]]) -> list[list[float]]:
    rows = len(data)
    cols = len(data[0])
    top = _mean(data[0])
    bottom = _mean(data[-1])
    left = _mean([row[0] for row in data])
    right = _mean([row[-1] for row in data])
    output = []
    for row in range(rows):
        row_trend = top + (bottom - top) * (row / max(1, rows - 1))
        out_row = []
        for col in range(cols):
            col_trend = left + (right - left) * (col / max(1, cols - 1))
            out_row.append(data[row][col] - (row_trend + col_trend) / 2.0)
        output.append(out_row)
    return output


def _laplace(data: list[list[float]]) -> list[list[float]]:
    rows = len(data)
    cols = len(data[0])
    output = []
    for row in range(rows):
        out_row = []
        for col in range(cols):
            center = data[row][col]
            up = data[max(0, row - 1)][col]
            down = data[min(rows - 1, row + 1)][col]
            left = data[row][max(0, col - 1)]
            right = data[row][min(cols - 1, col + 1)]
            out_row.append(abs(up + down + left + right - 4 * center))
        output.append(out_row)
    return output


def _canny_skimage(
    data: list[list[float]],
    *,
    sigma: float,
    low_threshold: float | None,
    high_threshold: float | None,
) -> list[list[float]]:
    try:
        from skimage.feature import canny
    except ImportError as exc:
        raise ImportError("Real Canny requires scikit-image. Install with `pip install -e '.[image]'`.") from exc

    edges = canny(
        data,
        sigma=sigma,
        low_threshold=low_threshold,
        high_threshold=high_threshold,
    )
    return [[1.0 if value else 0.0 for value in row] for row in edges.tolist()]


def _otsu_threshold(values: list[float]) -> float:
    if not values:
        return 0.0
    low, high = min(values), max(values)
    if low == high:
        return low
    bins = 64
    counts = [0] * bins
    for value in values:
        index = min(bins - 1, int((value - low) / (high - low) * (bins - 1)))
        counts[index] += 1
    total = len(values)
    sum_total = sum(index * count for index, count in enumerate(counts))
    weight_bg = 0
    sum_bg = 0.0
    best_variance = -1.0
    best_index = 0
    for index, count in enumerate(counts):
        weight_bg += count
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break
        sum_bg += index * count
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        variance = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if variance > best_variance:
            best_variance = variance
            best_index = index
    return low + (high - low) * (best_index / max(1, bins - 1))


def _remove_small_components(mask: list[list[int]], *, min_component_pixels: int) -> list[list[int]]:
    labels = _label_components(mask)
    keep = {label for label, pixels in labels.items() if len(pixels) >= min_component_pixels}
    return [[value if value in keep else 0 for value in row] for row in mask]


def _dilate(mask: list[list[int]], *, radius: int) -> list[list[int]]:
    radius = max(1, radius)
    rows = len(mask)
    cols = len(mask[0]) if rows else 0
    output = [[0 for _ in range(cols)] for _ in range(rows)]
    for row in range(rows):
        for col in range(cols):
            if not mask[row][col]:
                continue
            for r in range(max(0, row - radius), min(rows, row + radius + 1)):
                for c in range(max(0, col - radius), min(cols, col + radius + 1)):
                    if abs(r - row) + abs(c - col) <= radius:
                        output[r][c] = 1
    return output


def _erode(mask: list[list[int]], *, radius: int) -> list[list[int]]:
    radius = max(1, radius)
    rows = len(mask)
    cols = len(mask[0]) if rows else 0
    output = [[0 for _ in range(cols)] for _ in range(rows)]
    for row in range(rows):
        for col in range(cols):
            keep = True
            for r in range(row - radius, row + radius + 1):
                for c in range(col - radius, col + radius + 1):
                    if abs(r - row) + abs(c - col) > radius:
                        continue
                    if r < 0 or c < 0 or r >= rows or c >= cols or not mask[r][c]:
                        keep = False
                        break
                if not keep:
                    break
            output[row][col] = 1 if keep else 0
    return output


def _fill_holes(mask: list[list[int]]) -> list[list[int]]:
    rows = len(mask)
    cols = len(mask[0]) if rows else 0
    outside: set[tuple[int, int]] = set()
    stack = []
    for row in range(rows):
        stack.extend([(row, 0), (row, cols - 1)])
    for col in range(cols):
        stack.extend([(0, col), (rows - 1, col)])
    while stack:
        row, col = stack.pop()
        if (row, col) in outside or row < 0 or col < 0 or row >= rows or col >= cols or mask[row][col]:
            continue
        outside.add((row, col))
        stack.extend([(row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)])
    return [[1 if mask[row][col] or (row, col) not in outside else 0 for col in range(cols)] for row in range(rows)]


def _skeletonize_simple(mask: list[list[int]]) -> list[list[int]]:
    rows = len(mask)
    cols = len(mask[0]) if rows else 0
    output = [[0 for _ in range(cols)] for _ in range(rows)]
    labels = _label_components(mask)
    for pixels in labels.values():
        by_row: dict[int, list[int]] = {}
        by_col: dict[int, list[int]] = {}
        for row, col in pixels:
            by_row.setdefault(row, []).append(col)
            by_col.setdefault(col, []).append(row)
        row_span = max(by_row) - min(by_row) + 1
        col_span = max(by_col) - min(by_col) + 1
        if col_span >= row_span:
            for row, cols_for_row in by_row.items():
                output[row][round(_mean([float(col) for col in cols_for_row]))] = 1
        else:
            for col, rows_for_col in by_col.items():
                output[round(_mean([float(row) for row in rows_for_col]))][col] = 1
    return output


def _label_components(mask: list[list[int]]) -> dict[int, list[tuple[int, int]]]:
    rows = len(mask)
    cols = len(mask[0]) if rows else 0
    seen: set[tuple[int, int]] = set()
    labels: dict[int, list[tuple[int, int]]] = {}
    label = 1
    for row in range(rows):
        for col in range(cols):
            if not mask[row][col] or (row, col) in seen:
                continue
            pixels = []
            stack = [(row, col)]
            while stack:
                r, c = stack.pop()
                if (r, c) in seen or r < 0 or c < 0 or r >= rows or c >= cols or not mask[r][c]:
                    continue
                seen.add((r, c))
                pixels.append((r, c))
                stack.extend([(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)])
            labels[label] = pixels
            label += 1
    return labels


def _orientation_and_eccentricity(pixels: list[tuple[int, int]]) -> tuple[float | None, float | None]:
    if len(pixels) < 2:
        return None, None
    mean_r = _mean([float(r) for r, _ in pixels])
    mean_c = _mean([float(c) for _, c in pixels])
    var_r = _mean([(r - mean_r) ** 2 for r, _ in pixels])
    var_c = _mean([(c - mean_c) ** 2 for _, c in pixels])
    cov = _mean([(r - mean_r) * (c - mean_c) for r, c in pixels])
    angle = 0.5 * math.atan2(2 * cov, var_c - var_r)
    trace = var_r + var_c
    disc = math.sqrt(max(0.0, (var_c - var_r) ** 2 + 4 * cov * cov))
    major = (trace + disc) / 2.0
    minor = (trace - disc) / 2.0
    eccentricity = 0.0 if major <= 0 else math.sqrt(max(0.0, 1.0 - minor / major))
    return math.degrees(angle), eccentricity


def _classification_hint(pixels: list[tuple[int, int]], orientation: float | None) -> str:
    rows = [r for r, _ in pixels]
    cols = [c for _, c in pixels]
    height = max(rows) - min(rows) + 1
    width = max(cols) - min(cols) + 1
    elongation = max(height, width) / max(1, min(height, width))
    if elongation >= 3:
        return "elongated_boundary_candidate"
    if len(pixels) <= 3:
        return "small_noise_candidate"
    return "compact_contrast_candidate"
