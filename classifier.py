"""
AI-Powered Medical Image Classifier
Core classification engine using Anthropic Claude Vision API
"""

import anthropic
import base64
import json
import os
from pathlib import Path
from typing import Optional
import httpx


SYSTEM_PROMPT = """You are an expert medical imaging AI assistant trained to analyze medical images.
You provide detailed, structured analysis of medical images including:
- Image type identification (X-ray, MRI, CT scan, ultrasound, dermoscopy, histology, etc.)
- Anatomical region and structures visible
- Key findings and observations
- Potential diagnoses ranked by likelihood with confidence scores (0-100)
- Severity assessment (Normal / Mild / Moderate / Severe / Critical)
- Recommendations for follow-up

IMPORTANT: Always clarify this is an AI-assisted analysis tool and not a replacement for professional medical diagnosis.

Respond ONLY with a valid JSON object (no markdown, no preamble) with this exact structure:
{
  "image_type": "string",
  "anatomical_region": "string",
  "quality_score": number (0-100),
  "findings": ["string", ...],
  "diagnoses": [
    {
      "condition": "string",
      "confidence": number (0-100),
      "severity": "Normal|Mild|Moderate|Severe|Critical",
      "description": "string"
    }
  ],
  "recommendations": ["string", ...],
  "disclaimer": "string",
  "processing_time_ms": number
}"""


class MedicalImageClassifier:
    def __init__(self, api_key: Optional[str] = None):
        self.client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self.model = "claude-opus-4-20250514"

    def encode_image_file(self, image_path: str) -> tuple[str, str]:
        """Encode a local image file to base64."""
        path = Path(image_path)
        ext = path.suffix.lower()
        media_type_map = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".gif": "image/gif",
            ".webp": "image/webp",
        }
        media_type = media_type_map.get(ext, "image/jpeg")
        with open(image_path, "rb") as f:
            data = base64.standard_b64encode(f.read()).decode("utf-8")
        return data, media_type

    def encode_image_bytes(self, image_bytes: bytes, media_type: str = "image/jpeg") -> str:
        """Encode raw bytes to base64."""
        return base64.standard_b64encode(image_bytes).decode("utf-8")

    def classify_from_file(self, image_path: str) -> dict:
        """Classify a medical image from a local file path."""
        import time
        start = time.time()
        data, media_type = self.encode_image_file(image_path)
        result = self._classify(data, media_type)
        result["processing_time_ms"] = int((time.time() - start) * 1000)
        return result

    def classify_from_bytes(self, image_bytes: bytes, media_type: str = "image/jpeg") -> dict:
        """Classify a medical image from raw bytes."""
        import time
        start = time.time()
        data = self.encode_image_bytes(image_bytes, media_type)
        result = self._classify(data, media_type)
        result["processing_time_ms"] = int((time.time() - start) * 1000)
        return result

    def classify_from_url(self, url: str) -> dict:
        """Classify a medical image from a URL."""
        import time
        start = time.time()
        response = httpx.get(url)
        response.raise_for_status()
        media_type = response.headers.get("content-type", "image/jpeg").split(";")[0]
        data = self.encode_image_bytes(response.content, media_type)
        result = self._classify(data, media_type)
        result["processing_time_ms"] = int((time.time() - start) * 1000)
        return result

    def _classify(self, image_data: str, media_type: str) -> dict:
        """Internal classification method."""
        message = self.client.messages.create(
            model=self.model,
            max_tokens=2048,
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": image_data,
                            },
                        },
                        {
                            "type": "text",
                            "text": "Analyze this medical image and provide a detailed classification report.",
                        },
                    ],
                }
            ],
        )
        raw = message.content[0].text.strip()
        # Strip markdown fences if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        return json.loads(raw)

    def batch_classify(self, image_paths: list[str]) -> list[dict]:
        """Classify multiple images."""
        results = []
        for path in image_paths:
            try:
                result = self.classify_from_file(path)
                result["file"] = path
                result["status"] = "success"
            except Exception as e:
                result = {"file": path, "status": "error", "error": str(e)}
            results.append(result)
        return results


def generate_report(classification: dict, output_path: Optional[str] = None) -> str:
    """Generate a human-readable report from classification results."""
    lines = [
        "=" * 60,
        "        MEDICAL IMAGE ANALYSIS REPORT",
        "=" * 60,
        f"Image Type       : {classification.get('image_type', 'Unknown')}",
        f"Anatomical Region: {classification.get('anatomical_region', 'Unknown')}",
        f"Image Quality    : {classification.get('quality_score', 0)}/100",
        f"Processing Time  : {classification.get('processing_time_ms', 0)} ms",
        "",
        "FINDINGS:",
    ]
    for finding in classification.get("findings", []):
        lines.append(f"  • {finding}")

    lines += ["", "DIAGNOSES (ranked by confidence):"]
    for i, dx in enumerate(classification.get("diagnoses", []), 1):
        lines.append(
            f"  {i}. {dx['condition']} — {dx['confidence']}% confidence [{dx['severity']}]"
        )
        lines.append(f"     {dx['description']}")

    lines += ["", "RECOMMENDATIONS:"]
    for rec in classification.get("recommendations", []):
        lines.append(f"  → {rec}")

    lines += ["", "─" * 60, f"⚠  {classification.get('disclaimer', '')}", "=" * 60]
    report = "\n".join(lines)

    if output_path:
        with open(output_path, "w") as f:
            f.write(report)
        print(f"Report saved to: {output_path}")

    return report


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python classifier.py <image_path_or_url>")
        sys.exit(1)

    classifier = MedicalImageClassifier()
    source = sys.argv[1]

    print(f"Analyzing: {source}")
    print("Please wait...\n")

    if source.startswith("http"):
        result = classifier.classify_from_url(source)
    else:
        result = classifier.classify_from_file(source)

    report = generate_report(result)
    print(report)
