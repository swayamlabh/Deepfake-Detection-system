"""Image forensics features for AI-assisted deepfake screening.

This module intentionally avoids shipping a fake pre-trained model. Instead, it
combines lightweight, explainable image-forensic signals into a calibrated risk
score that can be used as a demo baseline or paired with a production model.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module, util
from pathlib import Path
from typing import BinaryIO, Iterable


@dataclass(frozen=True)
class DetectionResult:
    """A structured response returned by the detector."""

    score: float
    label: str
    confidence: str
    features: dict[str, float]
    explanations: list[str]

    @property
    def percentage(self) -> int:
        """Return the risk score as a rounded percentage."""
        return round(self.score * 100)


class ImageDeepfakeDetector:
    """Explainable detector that scores image manipulation risk.

    The detector calculates cheap forensic indicators commonly used for image
    manipulation screening. When Pillow is installed it analyzes normalized RGB
    pixels. In minimal environments it falls back to deterministic byte-level
    signals, keeping the CLI and tests usable without compiled dependencies.
    The final score is a weighted heuristic and should be treated as a screening
    aid rather than a definitive authenticity verdict.
    """

    image_size = (256, 256)

    def analyze_path(self, image_path: str | Path) -> DetectionResult:
        """Analyze an image from disk."""
        return self.analyze_bytes(Path(image_path).read_bytes())

    def analyze_file(self, file_obj: BinaryIO) -> DetectionResult:
        """Analyze an uploaded file-like object."""
        return self.analyze_bytes(file_obj.read())

    def analyze_bytes(self, image_bytes: bytes) -> DetectionResult:
        """Analyze raw image bytes and return a risk assessment."""
        if util.find_spec("PIL") is not None:
            features = self._pixel_features(image_bytes)
        else:
            features = self._byte_features(image_bytes)
        score = self._score(features)
        return DetectionResult(
            score=score,
            label=self._label(score),
            confidence=self._confidence(score),
            features=features,
            explanations=self._explanations(features),
        )

    def analyze_image(self, image) -> DetectionResult:
        """Analyze a PIL image object when Pillow is available."""
        features = self._pixel_features_from_image(image)
        score = self._score(features)
        return DetectionResult(
            score=score,
            label=self._label(score),
            confidence=self._confidence(score),
            features=features,
            explanations=self._explanations(features),
        )

    def _pixel_features(self, image_bytes: bytes) -> dict[str, float]:
        Image = import_module("PIL.Image")
        with Image.open(__import__("io").BytesIO(image_bytes)) as image:
            return self._pixel_features_from_image(image)

    def _pixel_features_from_image(self, image) -> dict[str, float]:
        ImageChops = import_module("PIL.ImageChops")
        ImageEnhance = import_module("PIL.ImageEnhance")
        ImageFilter = import_module("PIL.ImageFilter")
        ImageStat = import_module("PIL.ImageStat")
        BytesIO = import_module("io").BytesIO

        rgb = image.convert("RGB")
        normalized = rgb.resize(self.image_size)
        buffer = BytesIO()
        normalized.save(buffer, format="JPEG", quality=90)
        buffer.seek(0)
        recompressed = import_module("PIL.Image").open(buffer).convert("RGB")
        ela = ImageChops.difference(normalized, recompressed)
        extrema = ela.getextrema()
        max_diff = max(channel_max for _, channel_max in extrema) or 1
        ela = ImageEnhance.Brightness(ela).enhance(255 / max_diff)

        grayscale = normalized.convert("L")
        blurred = grayscale.filter(ImageFilter.GaussianBlur(radius=1.5))
        residual = ImageChops.difference(grayscale, blurred)
        edges = grayscale.filter(ImageFilter.FIND_EDGES)

        pixels = list(normalized.getdata())
        red_green = self._mean(abs(r - g) for r, g, _ in pixels) / 255
        green_blue = self._mean(abs(g - b) for _, g, b in pixels) / 255
        red_blue = self._mean(abs(r - b) for r, _, b in pixels) / 255
        edge_values = [value / 255 for value in edges.getdata()]
        edge_mean = self._mean(edge_values)
        edge_std = self._std(edge_values)

        return {
            "error_level_variance": self._clip(ImageStat.Stat(ela).stddev[0] / 64),
            "high_frequency_noise": self._clip(ImageStat.Stat(residual).stddev[0] / 32),
            "channel_disagreement": self._clip((red_green + green_blue + red_blue) / 1.2),
            "compression_artifacts": self._byte_features(buffer.getvalue())["compression_artifacts"],
            "edge_inconsistency": self._clip(edge_std / (edge_mean * 4)) if edge_mean else 0.0,
        }

    def _byte_features(self, image_bytes: bytes) -> dict[str, float]:
        if not image_bytes:
            return {
                "error_level_variance": 0.0,
                "high_frequency_noise": 0.0,
                "channel_disagreement": 0.0,
                "compression_artifacts": 0.0,
                "edge_inconsistency": 0.0,
            }

        sample = list(image_bytes[:250_000])
        diffs = [abs(current - previous) for previous, current in zip(sample, sample[1:])]
        chunk_means = self._chunk_means(sample, chunk_size=512)
        even_bytes = sample[0::2]
        odd_bytes = sample[1::2]
        marker_count = image_bytes.count(b"\xff\xd8") + image_bytes.count(b"\xff\xda")
        marker_count += image_bytes.count(b"IDAT") + image_bytes.count(b"WEBP")

        return {
            "error_level_variance": self._clip(self._std(chunk_means) / 90),
            "high_frequency_noise": self._clip(self._mean(diffs) / 96),
            "channel_disagreement": self._clip(abs(self._mean(even_bytes) - self._mean(odd_bytes)) / 80),
            "compression_artifacts": self._clip(marker_count / 8),
            "edge_inconsistency": self._clip(self._std(diffs) / 100),
        }

    def _score(self, features: dict[str, float]) -> float:
        weights = {
            "error_level_variance": 0.3,
            "high_frequency_noise": 0.25,
            "channel_disagreement": 0.15,
            "compression_artifacts": 0.15,
            "edge_inconsistency": 0.15,
        }
        weighted_score = sum(features[name] * weight for name, weight in weights.items())
        return self._clip(weighted_score)

    def _label(self, score: float) -> str:
        if score >= 0.67:
            return "High deepfake risk"
        if score >= 0.38:
            return "Needs review"
        return "Low deepfake risk"

    def _confidence(self, score: float) -> str:
        distance_from_midpoint = abs(score - 0.5)
        if distance_from_midpoint >= 0.3:
            return "High"
        if distance_from_midpoint >= 0.15:
            return "Medium"
        return "Low"

    def _explanations(self, features: dict[str, float]) -> list[str]:
        sorted_features = sorted(features.items(), key=lambda item: item[1], reverse=True)
        messages = []
        labels = {
            "error_level_variance": "uneven recompression or byte-distribution artifacts",
            "high_frequency_noise": "unusual high-frequency texture",
            "channel_disagreement": "color-channel or byte-pair inconsistencies",
            "compression_artifacts": "container and compression artifacts",
            "edge_inconsistency": "irregular edge or transition sharpness",
        }
        for name, value in sorted_features[:3]:
            messages.append(f"{labels[name]} contributed {round(value * 100)}% signal strength")
        return messages

    def _chunk_means(self, values: list[int], chunk_size: int) -> list[float]:
        return [self._mean(values[index : index + chunk_size]) for index in range(0, len(values), chunk_size)]

    def _mean(self, values: Iterable[float]) -> float:
        values = list(values)
        if not values:
            return 0.0
        return sum(values) / len(values)

    def _std(self, values: Iterable[float]) -> float:
        values = list(values)
        if not values:
            return 0.0
        mean = self._mean(values)
        return (sum((value - mean) ** 2 for value in values) / len(values)) ** 0.5

    def _clip(self, value: float) -> float:
        return max(0.0, min(1.0, float(value)))
