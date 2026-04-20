from __future__ import annotations

from dummy_agent.scifireaders_mcp import (
    SciFiReadersMCPConfig,
    describe_scifireaders_payload,
    read_spm_via_scifireaders_mcp,
    spm_image_from_scifireaders_payload,
)
from dummy_agent.spm import ChannelNotFoundError, SPMImage, analyze_spm_image, load_spm_image
from dummy_agent.tools import SciFiReadersMCPImportTool, SPMAnalysisTool, SPMImportTool


def test_load_spm_image_from_csv(tmp_path) -> None:
    path = tmp_path / "image.csv"
    path.write_text("0,0,5\n0,0,5\n1,1,6\n", encoding="utf-8")

    image = load_spm_image(path)

    assert image.shape == (3, 3)
    assert image.metadata["reader"] == "csv_numeric_grid"


def test_analyze_spm_image_detects_boundary() -> None:
    image = SPMImage(
        image=[
            [0, 0, 0, 8, 8, 8],
            [0, 0, 0, 8, 8, 8],
            [0, 0, 0, 8, 8, 8],
            [0, 0, 0, 8, 8, 8],
        ],
        source="synthetic",
    )

    analysis = analyze_spm_image(image, gradient_sigma=0.5, min_component_pixels=2)

    assert analysis.boundary_pixel_count > 0
    assert analysis.components


def test_spm_tools_round_trip(tmp_path) -> None:
    path = tmp_path / "image.csv"
    path.write_text("0,0,5\n0,0,5\n1,1,6\n", encoding="utf-8")

    imported = SPMImportTool().run(path=str(path))
    analyzed = SPMAnalysisTool().run(image_json=imported.content, gradient_sigma=0.5)

    assert "SPM analysis" in analyzed.content


def test_scifireaders_mcp_payload_to_spm_image() -> None:
    image = spm_image_from_scifireaders_payload(_fake_scifireaders_payload(), source="sample.ibw", channel="height")

    assert image.shape == (2, 3)
    assert image.channel == "Height"
    assert image.channel_names == ["Height", "Amplitude"]
    assert image.metadata["selected_reader"]["name"] == "IgorIBWReader"
    assert image.original_metadata["Height"]["scan_size"] == "1 um"
    assert image.get_channel("amplitude").units == "V"


def test_scifireaders_mcp_payload_can_be_wrapped_by_mcp_client() -> None:
    wrapped = {"result": {"payload": _fake_scifireaders_payload()}}

    image = spm_image_from_scifireaders_payload(wrapped, source="sample.ibw", channel="height")

    assert image.channel_names == ["Height", "Amplitude"]
    assert image.channel == "Height"


def test_scifireaders_mcp_payload_shape_is_descriptive() -> None:
    description = describe_scifireaders_payload({"result": {"dataset_count": 0}})

    assert "result" in description
    assert "dataset_count" in description


def test_scifireaders_mcp_import_tool_uses_real_schema() -> None:
    calls = []

    def fake_call_tool(name, arguments):
        calls.append((name, arguments))
        return _fake_scifireaders_payload()

    tool = SciFiReadersMCPImportTool(
        config=SciFiReadersMCPConfig(command="scifireaders-mcp"),
        call_tool=fake_call_tool,
    )

    result = tool.run(file_path="sample.ibw", channel="height")

    assert calls == [("read_scifireaders_file", {"file_path": "sample.ibw", "return_mode": "data"})]
    assert "sample.ibw" in result.content


def test_read_spm_via_scifireaders_mcp_with_injected_call_tool() -> None:
    image = read_spm_via_scifireaders_mcp(
        "sample.ibw",
        channel="height",
        config=SciFiReadersMCPConfig(command="python"),
        call_tool=lambda name, arguments: _fake_scifireaders_payload(),
    )

    assert image.image == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
    assert image.get_channel("Amplitude").data == [[10.0, 11.0, 12.0], [13.0, 14.0, 15.0]]


def test_spm_analysis_can_choose_channel() -> None:
    image = spm_image_from_scifireaders_payload(_fake_scifireaders_payload(), source="sample.ibw", channel="amplitude")

    analysis = analyze_spm_image(image, channel="amplitude", gradient_sigma=0.5, min_component_pixels=1)

    assert "Analyzed channel: Amplitude (V)." in analysis.notes


def test_missing_channel_raises_clear_error() -> None:
    image = spm_image_from_scifireaders_payload(_fake_scifireaders_payload(), source="sample.ibw", channel="height")

    try:
        image.get_channel("phase")
    except ChannelNotFoundError as exc:
        assert exc.requested == "phase"
        assert exc.available == ["Height", "Amplitude"]
    else:
        raise AssertionError("Expected ChannelNotFoundError")


def test_mcp_normalization_rejects_unknown_requested_channel() -> None:
    try:
        spm_image_from_scifireaders_payload(_fake_scifireaders_payload(), source="sample.ibw", channel="phase")
    except ChannelNotFoundError as exc:
        assert "Height" in exc.available
        assert "Amplitude" in exc.available
    else:
        raise AssertionError("Expected ChannelNotFoundError")


def _fake_scifireaders_payload():
    return {
        "file_path": "sample.ibw",
        "return_mode": "data",
        "selected_reader": {
            "name": "IgorIBWReader",
            "module": "SciFiReaders.readers.microscopy.spm.afm",
            "doc": "Read Igor binary wave files.",
        },
        "matched_readers": [{"name": "IgorIBWReader"}],
        "dataset_count": 1,
        "datasets": {
            "Height": {
                "title": "Height",
                "quantity": "height",
                "units": "nm",
                "data_type": "IMAGE",
                "shape": [2, 3],
                "dtype": "float64",
                "data": [[0, 1, 2], [3, 4, 5]],
                "metadata": {"bias": "unknown"},
                "original_metadata": {"scan_size": "1 um"},
                "dimensions": [],
            },
            "Amplitude": {
                "title": "Amplitude",
                "quantity": "amplitude",
                "units": "V",
                "data_type": "IMAGE",
                "shape": [2, 3],
                "dtype": "float64",
                "data": [[10, 11, 12], [13, 14, 15]],
                "metadata": {"drive": "unknown"},
                "original_metadata": {"lockin": "A"},
                "dimensions": [],
            },
        },
    }
