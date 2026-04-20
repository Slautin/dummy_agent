from __future__ import annotations

from dummy_agent.spm import ChannelNotFoundError, SPMChannel, SPMImage
from dummy_agent.spm_processing import (
    ProcessedSPMImage,
    SPMComponentTable,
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
from dummy_agent.tools import (
    CompareSPMChannelsTool,
    ComputeSPMEdgesTool,
    FilterSPMImageTool,
    InspectSPMChannelsTool,
    MeasureSPMComponentsTool,
    MorphologySPMMaskTool,
    NormalizeSPMChannelTool,
    SegmentSPMRegionsTool,
)


def test_processing_pipeline_produces_measured_components() -> None:
    spm = _synthetic_multichannel_spm()

    normalized = normalize_spm_channel(spm, channel="height")
    filtered = filter_spm_image(normalized, method="median", size=3)
    edges = compute_spm_edges(filtered, method="gradient_magnitude", sigma=0.0)
    mask = segment_spm_regions(edges, threshold_method="percentile", percentile=70, min_component_pixels=2)
    refined = morphology_spm_mask(mask, operation="close", radius=1)
    table = measure_spm_components(spm, refined, measure_channels=["Height", "Amplitude"])
    comparison = compare_spm_channels(spm, refined, channels=["Height", "Amplitude"])

    assert table.components
    assert table.components[0].mean_values
    assert comparison["comparisons"]


def test_processing_tools_round_trip_json_payloads() -> None:
    spm = _synthetic_multichannel_spm()
    spm_json = spm.to_json()

    inspected = InspectSPMChannelsTool().run(spm_json=spm_json)
    normalized = NormalizeSPMChannelTool().run(spm_json=spm_json, channel="height")
    filtered = FilterSPMImageTool().run(image_json=normalized.content, method="gaussian", sigma=0.5)
    edges = ComputeSPMEdgesTool().run(image_json=filtered.content, method="canny_simple")
    mask = SegmentSPMRegionsTool().run(image_json=edges.content, threshold_method="mean_std", std_factor=0.2, min_component_pixels=1)
    refined = MorphologySPMMaskTool().run(mask_json=mask.content, operation="fill_holes")
    measured = MeasureSPMComponentsTool().run(spm_json=spm_json, mask_json=refined.content, measure_channels=["Height"])
    compared = CompareSPMChannelsTool().run(spm_json=spm_json, mask_json=refined.content, channels=["Height", "Amplitude"])

    assert inspected.data["channel_count"] == 2
    assert ProcessedSPMImage.from_json(normalized.content).source_channel == "Height"
    assert SPMMask.from_json(refined.content).shape == spm.shape
    assert measured.data["component_count"] >= 1
    assert compared.data["comparisons"]

    component_table = SPMComponentTable.from_json(measured.content)
    assert component_table.components


def test_processing_missing_channel_is_explicit() -> None:
    try:
        normalize_spm_channel(_synthetic_multichannel_spm(), channel="phase")
    except ChannelNotFoundError as exc:
        assert exc.available == ["Height", "Amplitude"]
    else:
        raise AssertionError("Expected ChannelNotFoundError")


def test_inspection_preserves_channel_knowledge() -> None:
    summary = inspect_spm_channels(_synthetic_multichannel_spm())

    assert summary["primary_channel"] == "Height"
    assert summary["channels"][0]["units"] == "nm"
    assert summary["channels"][1]["quantity"] == "amplitude"


def test_morphology_operations_are_json_safe() -> None:
    mask = SPMMask(
        mask=[
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 0, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
        ],
        source="synthetic",
        source_channel="Height",
        method="test",
        parameters={},
    )

    filled = morphology_spm_mask(mask, operation="fill_holes")
    skeleton = morphology_spm_mask(filled, operation="skeletonize_simple")

    assert filled.mask[2][2] == 1
    assert sum(sum(row) for row in skeleton.mask) > 0


def test_canny_skimage_reports_missing_optional_dependency_when_needed() -> None:
    image = normalize_spm_channel(_synthetic_multichannel_spm(), channel="height")
    try:
        edges = compute_spm_edges(image, method="canny_skimage")
    except ImportError as exc:
        assert "scikit-image" in str(exc)
    else:
        assert edges.shape == image.shape


def _synthetic_multichannel_spm() -> SPMImage:
    height = SPMChannel(
        name="Height",
        data=[
            [0, 0, 0, 6, 6, 6],
            [0, 0, 0, 6, 6, 6],
            [0, 0, 0, 6, 6, 6],
            [1, 1, 1, 7, 7, 7],
        ],
        units="nm",
        quantity="height",
        title="Height",
        metadata={"scan_axis": "x"},
        original_metadata={"scan_size": "1 um"},
    )
    amplitude = SPMChannel(
        name="Amplitude",
        data=[
            [1, 1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0, 0],
        ],
        units="V",
        quantity="amplitude",
        title="Amplitude",
    )
    return SPMImage.from_channels(
        source="synthetic",
        channels={"Height": height, "Amplitude": amplitude},
        primary_channel="Height",
        metadata={"source_transport": "test"},
    )
