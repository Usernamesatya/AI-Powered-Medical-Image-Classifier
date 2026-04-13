# AI-Powered Medical Image Classifier

A production-ready data science project that uses **Claude Vision AI** to classify medical images including X-rays, MRIs, CT scans, ultrasounds, dermoscopy, and histology slides.

---

## Project Structure

```
medical-image-classifier/
├── src/
│   ├── classifier.py      # Core AI classification engine
│   └── api.py             # FastAPI REST backend
├── notebooks/
│   └── exploration.ipynb  # Data science analysis notebook
├── tests/
│   └── test_classifier.py # Unit tests (pytest)
├── data/                  # Sample outputs & results
├── models/                # Saved model artifacts
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set your Anthropic API key
```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```

---

## Usage

### Python SDK (Direct)
```python
from src.classifier import MedicalImageClassifier, generate_report

classifier = MedicalImageClassifier()

# From local file
result = classifier.classify_from_file("chest_xray.jpg")

# From URL
result = classifier.classify_from_url("https://example.com/scan.png")

# From bytes (e.g., from a web upload)
with open("scan.jpg", "rb") as f:
    result = classifier.classify_from_bytes(f.read(), "image/jpeg")

# Generate text report
print(generate_report(result))

# Batch classification
results = classifier.batch_classify(["img1.jpg", "img2.jpg", "img3.jpg"])
```

### Command Line
```bash
# Classify a local file
python src/classifier.py path/to/scan.jpg

# Classify from URL
python src/classifier.py https://example.com/xray.jpg
```

### REST API Server
```bash
uvicorn src.api:app --reload --port 8000
```

**Endpoints:**
| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | API info |
| GET | `/health` | Health check |
| POST | `/classify/upload` | Upload & classify image file |
| POST | `/classify/url` | Classify image from URL |
| GET | `/jobs/{job_id}` | Get job result |
| GET | `/jobs` | List all jobs |

**Example upload:**
```bash
curl -X POST http://localhost:8000/classify/upload \
  -F "file=@chest_xray.jpg"
```

**Example URL classification:**
```bash
curl -X POST http://localhost:8000/classify/url \
  -H "Content-Type: application/json" \
  -d '{"url": "https://example.com/scan.png"}'
```

### Jupyter Notebook
```bash
jupyter notebook notebooks/exploration.ipynb
```

---

## Classification Output Schema

```json
{
  "image_type": "Chest X-ray",
  "anatomical_region": "Thorax",
  "quality_score": 85,
  "findings": [
    "Bilateral lung fields visible",
    "Increased opacity in right lower lobe"
  ],
  "diagnoses": [
    {
      "condition": "Community-acquired pneumonia",
      "confidence": 82,
      "severity": "Moderate",
      "description": "Consolidation pattern consistent with bacterial pneumonia"
    }
  ],
  "recommendations": [
    "Correlate with clinical symptoms and lab results",
    "Consider sputum culture",
    "Follow-up chest X-ray in 6-8 weeks"
  ],
  "disclaimer": "AI-assisted analysis only. Not a substitute for radiologist review.",
  "processing_time_ms": 1450
}
```

---

## Running Tests
```bash
pytest tests/ -v
```

---

## Supported Image Types
- **Radiology**: X-rays, CT scans, MRI
- **Cardiology**: Echo, cardiac MRI
- **Dermatology**: Dermoscopy images, skin lesion photos
- **Pathology**: Histology slides, cytology
- **Ophthalmology**: Fundus images, OCT scans
- **Ultrasound**: Abdominal, obstetric, vascular

---

## ⚠️ Medical Disclaimer

This tool is for **research and educational purposes only**. It is not a medical device and should not be used for clinical diagnosis. Always consult qualified medical professionals for healthcare decisions.

---

## Tech Stack
- **AI Model**: Anthropic Claude (Vision)
- **Backend**: FastAPI + Uvicorn
- **Data Science**: pandas, matplotlib, seaborn, Jupyter
- **Testing**: pytest
