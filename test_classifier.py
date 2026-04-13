"""
Tests for AI Medical Image Classifier
Run: pytest tests/ -v
"""

import pytest
import json
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


class TestClassificationResponseSchema:
    """Validate the schema of classification results."""

    REQUIRED_KEYS = {
        "image_type", "anatomical_region", "quality_score",
        "findings", "diagnoses", "recommendations", "disclaimer"
    }
    DIAGNOSIS_KEYS = {"condition", "confidence", "severity", "description"}
    VALID_SEVERITIES = {"Normal", "Mild", "Moderate", "Severe", "Critical"}

    def validate_classification(self, result: dict):
        """Assert all required fields are present and valid."""
        assert isinstance(result, dict), "Result must be a dict"

        missing = self.REQUIRED_KEYS - set(result.keys())
        assert not missing, f"Missing required keys: {missing}"

        assert isinstance(result["quality_score"], (int, float))
        assert 0 <= result["quality_score"] <= 100

        assert isinstance(result["findings"], list)
        assert isinstance(result["recommendations"], list)
        assert isinstance(result["diagnoses"], list)
        assert len(result["diagnoses"]) > 0, "Must have at least one diagnosis"

        for dx in result["diagnoses"]:
            missing_dx = self.DIAGNOSIS_KEYS - set(dx.keys())
            assert not missing_dx, f"Diagnosis missing keys: {missing_dx}"
            assert 0 <= dx["confidence"] <= 100
            assert dx["severity"] in self.VALID_SEVERITIES, \
                f"Invalid severity: {dx['severity']}"

    def test_sample_valid_response(self):
        """Test that a well-formed response passes validation."""
        sample = {
            "image_type": "Chest X-ray",
            "anatomical_region": "Thorax",
            "quality_score": 85,
            "findings": ["Bilateral lung fields visible", "No pleural effusion"],
            "diagnoses": [
                {
                    "condition": "Pneumonia",
                    "confidence": 78,
                    "severity": "Moderate",
                    "description": "Consolidation pattern in right lower lobe"
                },
                {
                    "condition": "Normal",
                    "confidence": 22,
                    "severity": "Normal",
                    "description": "Could be normal variant"
                }
            ],
            "recommendations": ["Clinical correlation advised", "Follow-up in 2 weeks"],
            "disclaimer": "AI analysis only. Consult a radiologist.",
            "processing_time_ms": 1200
        }
        self.validate_classification(sample)

    def test_missing_required_key_fails(self):
        """Test that a response missing required keys fails validation."""
        bad_response = {"image_type": "X-ray"}
        with pytest.raises(AssertionError):
            self.validate_classification(bad_response)

    def test_invalid_confidence_range(self):
        """Test that confidence > 100 fails validation."""
        bad = {
            "image_type": "MRI", "anatomical_region": "Brain",
            "quality_score": 90, "findings": [], "recommendations": [],
            "disclaimer": "test",
            "diagnoses": [
                {"condition": "Tumor", "confidence": 150,
                 "severity": "Severe", "description": "Out of range"}
            ]
        }
        with pytest.raises(AssertionError):
            self.validate_classification(bad)

    def test_invalid_severity_fails(self):
        """Test that an invalid severity value fails validation."""
        bad = {
            "image_type": "MRI", "anatomical_region": "Brain",
            "quality_score": 90, "findings": [], "recommendations": [],
            "disclaimer": "test",
            "diagnoses": [
                {"condition": "Tumor", "confidence": 80,
                 "severity": "Unknown", "description": "Bad severity"}
            ]
        }
        with pytest.raises(AssertionError):
            self.validate_classification(bad)


class TestReportGeneration:
    """Test the report generation utility."""

    def test_generate_report_returns_string(self):
        from classifier import generate_report
        sample = {
            "image_type": "CT Scan",
            "anatomical_region": "Abdomen",
            "quality_score": 90,
            "findings": ["Liver appears normal"],
            "diagnoses": [
                {"condition": "Normal", "confidence": 95,
                 "severity": "Normal", "description": "No abnormalities"}
            ],
            "recommendations": ["No further action"],
            "disclaimer": "For informational purposes only.",
            "processing_time_ms": 800
        }
        report = generate_report(sample)
        assert isinstance(report, str)
        assert "CT Scan" in report
        assert "Abdomen" in report
        assert "Normal" in report

    def test_report_contains_all_sections(self):
        from classifier import generate_report
        sample = {
            "image_type": "X-ray", "anatomical_region": "Chest",
            "quality_score": 75, "findings": ["Finding A"],
            "diagnoses": [{"condition": "Condition B", "confidence": 60,
                           "severity": "Mild", "description": "Desc"}],
            "recommendations": ["Rec C"],
            "disclaimer": "Disclaimer here.", "processing_time_ms": 500
        }
        report = generate_report(sample)
        for section in ["FINDINGS", "DIAGNOSES", "RECOMMENDATIONS"]:
            assert section in report, f"Missing section: {section}"


class TestBase64Encoding:
    """Test image encoding utilities."""

    def test_encode_bytes_returns_string(self):
        from classifier import MedicalImageClassifier
        c = MedicalImageClassifier.__new__(MedicalImageClassifier)
        fake_bytes = b'\x89PNG\r\n\x1a\n' + b'\x00' * 100
        encoded = c.encode_image_bytes(fake_bytes, "image/png")
        assert isinstance(encoded, str)
        assert len(encoded) > 0

    def test_encode_is_valid_base64(self):
        import base64
        from classifier import MedicalImageClassifier
        c = MedicalImageClassifier.__new__(MedicalImageClassifier)
        data = b'Hello, Medical World!'
        encoded = c.encode_image_bytes(data)
        decoded = base64.standard_b64decode(encoded)
        assert decoded == data


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
