from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


class ChannelNotFoundError(KeyError):
    def __init__(self, requested: str | None, available: list[str]) -> None:
        self.requested = requested
        self.available = available
        super().__init__(
            f"SPM channel {requested!r} was not found. Available channels: {', '.join(available) or '<none>'}"
        )


@dataclass(frozen=True)
class SPMChannel:
    name: str
    data: list[list[float]]
    units: str = "a.u."
    quantity: str = ""
    title: str = ""
    data_type: str = ""
    dimensions: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    original_metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.data), len(self.data[0]) if self.data else 0)


@dataclass(frozen=True)
class SPMImage:
    image: list[list[float]]
    source: str
    channel: str = "height"
    units: str = "a.u."
    metadata: dict[str, Any] = field(default_factory=dict)
    original_metadata: dict[str, Any] = field(default_factory=dict)
    channels: dict[str, SPMChannel] = field(default_factory=dict)

    def __post_init__(self) -> None:
        primary = _validate_image(self.image)
        channels = dict(self.channels)
        if self.channel not in channels:
            channels[self.channel] = SPMChannel(
                name=self.channel,
                data=primary,
                units=self.units,
                quantity=self.channel,
                title=self.channel,
                metadata=dict(self.metadata),
                original_metadata=dict(self.original_metadata),
            )
        object.__setattr__(self, "image", primary)
        object.__setattr__(self, "channels", channels)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=True)

    @classmethod
    def from_json(cls, payload: str) -> SPMImage:
        data = json.loads(payload)
        if "channels" in data and data["channels"]:
            channels = {
                name: SPMChannel(
                    name=str(channel.get("name", name)),
                    data=_validate_image([[float(value) for value in row] for row in channel["data"]]),
                    units=str(channel.get("units", "a.u.")),
                    quantity=str(channel.get("quantity", "")),
                    title=str(channel.get("title", "")),
                    data_type=str(channel.get("data_type", "")),
                    dimensions=list(channel.get("dimensions", [])),
                    metadata=dict(channel.get("metadata", {})),
                    original_metadata=dict(channel.get("original_metadata", {})),
                )
                for name, channel in data["channels"].items()
            }
            primary_name = str(data.get("channel") or next(iter(channels)))
            primary = _get_channel_strict(channels, primary_name)
            return cls(
                image=primary.data,
                source=str(data.get("source", "")),
                channel=primary.name,
                units=primary.units,
                metadata=dict(data.get("metadata", {})),
                original_metadata=dict(data.get("original_metadata", {})),
                channels=channels,
            )
        return cls(
            image=[[float(value) for value in row] for row in data["image"]],
            source=str(data.get("source", "")),
            channel=str(data.get("channel", "height")),
            units=str(data.get("units", "a.u.")),
            metadata=dict(data.get("metadata", {})),
            original_metadata=dict(data.get("original_metadata", {})),
        )

    @classmethod
    def from_channels(
        cls,
        *,
        source: str,
        channels: dict[str, SPMChannel],
        primary_channel: str | None = None,
        metadata: dict[str, Any] | None = None,
        original_metadata: dict[str, Any] | None = None,
    ) -> SPMImage:
        if not channels:
            raise ValueError("SPMImage requires at least one channel.")
        selected = _require_channel_name(channels, primary_channel or next(iter(channels)))
        primary = channels[selected]
        return cls(
            image=primary.data,
            source=source,
            channel=primary.name,
            units=primary.units,
            metadata=metadata or {},
            original_metadata=original_metadata or {},
            channels=channels,
        )

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.image), len(self.image[0]) if self.image else 0)

    @property
    def channel_names(self) -> list[str]:
        return list(self.channels)

    def get_channel(self, name: str | None = None) -> SPMChannel:
        return _get_channel_strict(self.channels, name or self.channel)

    def with_primary_channel(self, name: str) -> SPMImage:
        channel = self.get_channel(name)
        return SPMImage.from_channels(
            source=self.source,
            channels=self.channels,
            primary_channel=channel.name,
            metadata=self.metadata,
            original_metadata=self.original_metadata,
        )


@dataclass(frozen=True)
class BoundaryComponent:
    label: str
    kind: str
    area_pixels: int
    centroid: tuple[float, float]
    bbox: tuple[int, int, int, int]
    mean_gradient: float


@dataclass(frozen=True)
class SPMAnalysis:
    source: str
    shape: tuple[int, int]
    threshold: float
    boundary_pixel_count: int
    components: list[BoundaryComponent]
    notes: list[str]

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=True)

    def summary(self) -> str:
        lines = [
            f"SPM analysis for {self.source}",
            f"Shape: {self.shape[0]} x {self.shape[1]}",
            f"Boundary threshold: {self.threshold:.4g}",
            f"Boundary pixels: {self.boundary_pixel_count}",
            "Components:",
        ]
        if not self.components:
            lines.append("- none detected")
        for component in self.components:
            lines.append(
                "- "
                f"{component.label}: {component.kind}, area={component.area_pixels}px, "
                f"centroid=({component.centroid[0]:.1f}, {component.centroid[1]:.1f}), "
                f"bbox={component.bbox}, mean_gradient={component.mean_gradient:.4g}"
            )
        if self.notes:
            lines.append("Notes:")
            lines.extend(f"- {note}" for note in self.notes)
        return "\n".join(lines)


def load_spm_image(path: str | Path, channel: str = "height") -> SPMImage:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(file_path)

    if file_path.suffix.lower() in {".csv", ".txt"}:
        return _load_numeric_grid(file_path, channel=channel)

    scifi_image = _try_load_with_scifireaders(file_path, channel=channel)
    if scifi_image:
        return scifi_image

    raise ValueError(
        f"Unsupported SPM file format: {file_path.suffix}. "
        "Use CSV/TXT for the local prototype or install SciFiReaders for instrument formats."
    )


def analyze_spm_image(
    spm_image: SPMImage,
    channel: str | None = None,
    gradient_sigma: float = 1.0,
    min_component_pixels: int = 2,
) -> SPMAnalysis:
    selected_channel = spm_image.get_channel(channel)
    image = _validate_image(selected_channel.data)
    gradient = gradient_magnitude(image)
    flat_gradient = [value for row in gradient for value in row]
    mean = sum(flat_gradient) / len(flat_gradient)
    variance = sum((value - mean) ** 2 for value in flat_gradient) / len(flat_gradient)
    threshold = mean + gradient_sigma * math.sqrt(variance)
    mask = [[value >= threshold for value in row] for row in gradient]
    components = _connected_components(mask, gradient, min_component_pixels=min_component_pixels)

    notes = [
        "Prototype heuristic: boundaries are high-gradient connected components.",
        "Classification is approximate; use calibrated SPM channels and domain knowledge for research decisions.",
        f"Analyzed channel: {selected_channel.name} ({selected_channel.units}).",
    ]
    return SPMAnalysis(
        source=spm_image.source,
        shape=selected_channel.shape,
        threshold=threshold,
        boundary_pixel_count=sum(1 for row in mask for value in row if value),
        components=components,
        notes=notes,
    )


def gradient_magnitude(image: list[list[float]]) -> list[list[float]]:
    rows = len(image)
    cols = len(image[0])
    gradient: list[list[float]] = []
    for row in range(rows):
        gradient_row: list[float] = []
        for col in range(cols):
            left = image[row][max(0, col - 1)]
            right = image[row][min(cols - 1, col + 1)]
            up = image[max(0, row - 1)][col]
            down = image[min(rows - 1, row + 1)][col]
            dx = (right - left) / 2.0
            dy = (down - up) / 2.0
            gradient_row.append(math.sqrt(dx * dx + dy * dy))
        gradient.append(gradient_row)
    return gradient


def _load_numeric_grid(path: Path, channel: str) -> SPMImage:
    rows: list[list[float]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        sample = handle.read(1024)
        handle.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters=",\t ;")
        reader = csv.reader(handle, dialect)
        for raw_row in reader:
            if not raw_row:
                continue
            try:
                rows.append([float(value) for value in raw_row if value.strip()])
            except ValueError:
                continue
    image = _validate_image(rows)
    spm_channel = SPMChannel(
        name=channel,
        data=image,
        units="a.u.",
        quantity=channel,
        title=channel,
        metadata={"reader": "csv_numeric_grid"},
    )
    return SPMImage(
        image=image,
        source=str(path),
        channel=channel,
        metadata={"reader": "csv_numeric_grid"},
        channels={channel: spm_channel},
    )


def _try_load_with_scifireaders(path: Path, channel: str) -> SPMImage | None:
    try:
        import SciFiReaders  # type: ignore
    except ImportError:
        return None

    # SciFiReaders reader classes vary by file format. This hook keeps the
    # prototype importable and gives us one place to wire exact MCP/reader calls.
    for factory_name in ("Reader", "SciFiReader"):
        factory = getattr(SciFiReaders, factory_name, None)
        if factory is None:
            continue
        try:
            reader = factory(str(path))
            datasets = reader.read()
        except Exception:
            continue
        image = _dataset_mapping_to_image(datasets)
        if image:
            return SPMImage(
                image=image,
                source=str(path),
                channel=channel,
                metadata={"reader": f"SciFiReaders.{factory_name}"},
            )
    return None


def _dataset_mapping_to_image(datasets: Any) -> list[list[float]] | None:
    if isinstance(datasets, dict):
        values = datasets.values()
    else:
        values = datasets if isinstance(datasets, list) else [datasets]
    for dataset in values:
        candidate = getattr(dataset, "compute", lambda: dataset)()
        data = getattr(candidate, "values", candidate)
        try:
            image = [[float(value) for value in row] for row in data]
        except TypeError:
            continue
        try:
            return _validate_image(image)
        except ValueError:
            continue
    return None


def _connected_components(
    mask: list[list[bool]],
    gradient: list[list[float]],
    min_component_pixels: int,
) -> list[BoundaryComponent]:
    rows = len(mask)
    cols = len(mask[0]) if rows else 0
    seen: set[tuple[int, int]] = set()
    components: list[BoundaryComponent] = []

    for row in range(rows):
        for col in range(cols):
            if not mask[row][col] or (row, col) in seen:
                continue
            pixels = _flood_fill(mask, row, col, seen)
            if len(pixels) < min_component_pixels:
                continue
            row_values = [pixel[0] for pixel in pixels]
            col_values = [pixel[1] for pixel in pixels]
            mean_gradient = sum(gradient[r][c] for r, c in pixels) / len(pixels)
            height = max(row_values) - min(row_values) + 1
            width = max(col_values) - min(col_values) + 1
            kind = "grain_boundary_candidate" if max(height, width) >= 3 * max(1, min(height, width)) else "domain_wall_candidate"
            components.append(
                BoundaryComponent(
                    label=f"component_{len(components) + 1}",
                    kind=kind,
                    area_pixels=len(pixels),
                    centroid=(sum(row_values) / len(pixels), sum(col_values) / len(pixels)),
                    bbox=(min(row_values), min(col_values), max(row_values), max(col_values)),
                    mean_gradient=mean_gradient,
                )
            )
    return components


def _flood_fill(mask: list[list[bool]], row: int, col: int, seen: set[tuple[int, int]]) -> list[tuple[int, int]]:
    rows = len(mask)
    cols = len(mask[0])
    stack = [(row, col)]
    pixels: list[tuple[int, int]] = []
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        r, c = current
        if r < 0 or c < 0 or r >= rows or c >= cols or not mask[r][c]:
            continue
        seen.add(current)
        pixels.append(current)
        stack.extend([(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)])
    return pixels


def _validate_image(image: list[list[float]]) -> list[list[float]]:
    if not image or not image[0]:
        raise ValueError("SPM image is empty.")
    width = len(image[0])
    if any(len(row) != width for row in image):
        raise ValueError("SPM image rows must all have the same length.")
    return image


def _select_channel_name(channels: dict[str, SPMChannel], requested: str | None) -> str:
    return _require_channel_name(channels, requested)


def _require_channel_name(channels: dict[str, SPMChannel], requested: str | None) -> str:
    return _get_channel_strict(channels, requested).name


def _get_channel_strict(channels: dict[str, SPMChannel], requested: str | None) -> SPMChannel:
    if not channels:
        raise ValueError("No SPM channels are available.")
    if requested and requested in channels:
        return channels[requested]
    if requested:
        requested_lower = requested.lower()
        for name, channel in channels.items():
            haystack = " ".join([name, channel.name, channel.title, channel.quantity]).lower()
            if requested_lower in haystack:
                return channel
    raise ChannelNotFoundError(requested, list(channels))
