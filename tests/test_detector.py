from pathlib import Path

from deepfake_detector import DetectionResult, ImageDeepfakeDetector


def test_analyze_bytes_returns_bounded_result():
    image_bytes = b"FAKEPNG" + bytes(range(256)) * 8

    result = ImageDeepfakeDetector().analyze_bytes(image_bytes)

    assert isinstance(result, DetectionResult)
    assert 0 <= result.score <= 1
    assert 0 <= result.percentage <= 100
    assert result.label in {"Low deepfake risk", "Needs review", "High deepfake risk"}
    assert result.confidence in {"Low", "Medium", "High"}
    assert set(result.features) == {
        "error_level_variance",
        "high_frequency_noise",
        "channel_disagreement",
        "compression_artifacts",
        "edge_inconsistency",
    }
    assert len(result.explanations) == 3


def test_analyze_path_accepts_saved_bytes(tmp_path: Path):
    image_path = tmp_path / "sample.jpg"
    image_path.write_bytes(b"\xff\xd8\xff\xda" + b"sample-image-data" * 20)

    result = ImageDeepfakeDetector().analyze_path(image_path)

    assert result.label
    assert isinstance(result.features["high_frequency_noise"], float)
