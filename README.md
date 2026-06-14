# 🔥 Fire & Smoke Detection

An AI-powered fire and smoke detection system using YOLOv8 with a modern web UI.

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Pre-trained Model

The model will be automatically downloaded on first run. If you want to download it manually:

```bash
python -c "from ultralytics import YOLO; YOLO('yolov8m.pt')"
```

### 3. Start the Server

```bash
python app.py
```

Then visit **http://localhost:5000**

---

## ✨ Features

- ✅ **Real-time Fire Detection** - Detects flames and smoke in images
- ✅ **Upload Images** - Drag & drop or click to upload
- ✅ **Alert System** - Visual warning for fire/no fire status
- ✅ **Detection Visualization** - Shows fire locations with bounding boxes
- ✅ **Confidence Scores** - Displays detection confidence
- ✅ **Modern Web UI** - Beautiful, responsive interface
- ✅ **Local Storage** - Save detection history

---

## 📂 Project Structure

```
fire-detection/
├── app.py                    # Flask backend
├── requirements.txt          # Dependencies
├── fire_detector.py          # Fire detection logic
├── templates/
│   └── index.html           # Web UI
├── static/
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── app.js
├── uploads/                 # User uploads
├── models/                  # Model storage
└── README.md
```

---

## 🤖 Model Information

- **Base Model**: YOLOv8 Medium (yolov8m.pt)
- **Framework**: PyTorch via Ultralytics
- **Classes Detected**: 
  - 🔥 Fire/Flame
  - 💨 Smoke
  - (Can detect 80+ other classes from COCO dataset)

---

## 📊 API Endpoints

### POST `/api/detect`
Detect fire/smoke in an image

**Request:**
```
Content-Type: multipart/form-data
- file: <image_file>
```

**Response:**
```json
{
  "success": true,
  "has_fire": true,
  "alert_level": "high",
  "detections": [
    {
      "class": "fire",
      "confidence": 0.92,
      "bbox": [100, 150, 300, 450]
    }
  ],
  "detection_count": 1,
  "result_image": "/uploads/result_xxx.jpg"
}
```

### GET `/api/classes`
Get supported detection classes

### GET `/api/history`
Get detection history

---

## 🔧 Configuration

Edit `app.py` to customize:

```python
# Model settings
MODEL_NAME = 'yolov8m.pt'  # nano/small/medium/large/xlarge
CONFIDENCE_THRESHOLD = 0.5

# File settings
UPLOAD_FOLDER = 'uploads'
MAX_FILE_SIZE = 100 * 1024 * 1024

# Fire-related classes
FIRE_CLASSES = ['fire', 'smoke', 'flame']
```

---

## ⚙️ Troubleshooting

### Model Download Slow?
- Models are cached after first download
- Check your internet connection
- Models are ~50-100MB in size

### GPU Not Detected?
- Install CUDA and cuDNN for GPU acceleration
- Fallback to CPU (slower but works)
- Check: `python -c "import torch; print(torch.cuda.is_available())"`

### Memory Issues?
- Use smaller model: `yolov8n.pt` (nano)
- Reduce image size: edit `imgsz=640` in code

---

## 📚 References

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [Fire Detection Datasets](https://universe.roboflow.com/search?q=fire)
- [YOLOv8 Docs](https://docs.ultralytics.com/)

---

## 📄 License

MIT License - Open Source

---

## 🚨 Safety Notice

This system is designed for demonstration and monitoring purposes. **For production fire detection systems, always combine with professional fire detection equipment and alarm systems.**
