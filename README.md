# FaceNet Face Recognition System for DRP-AI RZ/V2L

A complete face recognition pipeline using MobileNetV2-based FaceNet architecture, optimized for Renesas RZ/V2L DRP-AI deployment.

## 📁 Project Structure

```
Facenet/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── DRPAI_READY.md              # Deployment guide
├── drpai_deployment_guide.md   # Detailed DRP-AI instructions
│
├── 📊 Data Collection & Processing
├── capture_data.py             # Step 1: Capture face images via webcam
├── align_faces.py              # Step 2: Detect and align faces using MTCNN
│
├── 🧠 Model Training
├── train_facenet.py            # Step 3: Train DRP-AI compatible FaceNet model
├── train_simple.py             # Alternative training (if issues occur)
│
├── 🧪 Testing & Conversion
├── test_model.py               # Step 4: Test model with live webcam
├── test_simple.py              # Basic camera/detection test
├── convert_to_onnx.py          # ONNX conversion (optional)
├── convert_simple.py           # Simple conversion script
│
├── 📂 Generated Directories (after running)
├── dataset_raw/                # Raw captured images
├── dataset_aligned/            # Processed 160x160 face crops
├── facenet_savedmodel/         # SavedModel format (if generated)
│
└── 🎯 Output Files
    ├── my_facenet_model.h5     # Main DRP-AI ready model
    └── facenet_model.onnx      # ONNX format (if converted)
```

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Create virtual environment
python -m venv venv

# Activate environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Pipeline in Order

#### Step 1: Capture Training Data
```bash
python capture_data.py
```
- **What it does**: Opens webcam to capture face images
- **Input**: Your face via webcam
- **Output**: `dataset_raw/[person_name]/` with 20-30 images
- **Instructions**: 
  - Enter person name when prompted
  - Press 's' to save photos
  - Move head slightly between shots
  - Repeat for multiple people (minimum 2 required)

#### Step 2: Align Faces
```bash
python align_faces.py
```
- **What it does**: Detects faces and creates 160x160 aligned crops
- **Input**: `dataset_raw/` folder
- **Output**: `dataset_aligned/` with processed face images
- **Requirements**: Must have captured data first

#### Step 3: Train Model
```bash
python train_facenet.py
```
- **What it does**: Trains DRP-AI compatible FaceNet model
- **Input**: `dataset_aligned/` folder
- **Output**: `my_facenet_model.h5` (DRP-AI ready)
- **Duration**: ~10-15 minutes (30 epochs)
- **Requirements**: Minimum 2 people with multiple images each

#### Step 4: Test Model
```bash
python test_model.py
```
- **What it does**: Real-time face recognition via webcam
- **Input**: Live webcam feed
- **Output**: Face detection with name labels and confidence scores
- **Controls**: Press 'q' to quit

### 3. DRP-AI Deployment (Optional)
```bash
python convert_simple.py
```
- **What it does**: Prepares model for DRP-AI conversion
- **Output**: SavedModel format for DRP-AI Translator

## 📋 Requirements

### Hardware
- **Webcam**: For data capture and testing
- **CPU**: Any modern processor (GPU optional)
- **RAM**: 4GB minimum, 8GB recommended

### Software
- **Python**: 3.8-3.11
- **TensorFlow**: 2.13+
- **OpenCV**: For image processing
- **MTCNN**: For face detection

### Dependencies (requirements.txt)
```
opencv-python
mtcnn
numpy<1.24
tensorflow
matplotlib
tf2onnx
onnx
scipy
```

## 🎯 Key Features

### Model Architecture
- **Backbone**: MobileNetV2 (DRP-AI optimized)
- **Embedding**: 128-dimensional face vectors
- **Normalization**: Custom L2Normalize layer
- **Loss**: Triplet loss with margin 0.2

### DRP-AI Compatibility
- ✅ No Lambda layers
- ✅ Standard Keras operations only
- ✅ tf.nn.l2_normalize (hardware accelerated)
- ✅ INT8 quantization ready

### Performance
- **Training**: ~800 triplets per epoch
- **Inference**: Real-time on CPU
- **DRP-AI**: Expected 30-50 FPS on RZ/V2L

## 🔧 Troubleshooting

### Common Issues

**"No webcam found"**
```bash
# Test camera access
python test_simple.py
```

**"Need at least 2 people"**
- Capture data for multiple people using `capture_data.py`
- Each person needs 10+ images

**"Model loading error"**
- Ensure you completed training step
- Check `my_facenet_model.h5` exists

**"ONNX conversion fails"**
- Use `convert_simple.py` instead
- Direct .h5 to DRP-AI conversion is supported

### File Locations
- **Models**: `my_facenet_model.h5`
- **Training Data**: `dataset_aligned/`
- **Logs**: Console output during training

## 📊 Model Specifications

| Parameter | Value |
|-----------|-------|
| Input Size | 160×160×3 RGB |
| Output Size | 128D embedding |
| Model Size | ~9MB |
| Architecture | MobileNetV2 + Custom head |
| Quantization | INT8 ready |
| Target Hardware | RZ/V2L DRP-AI |

## 🎯 Next Steps

1. **Local Testing**: Verify model works with `test_model.py`
2. **DRP-AI Conversion**: Use Renesas DRP-AI Translator on `my_facenet_model.h5`
3. **Board Deployment**: Deploy to RZ/V2L with DRP-AI runtime
4. **Performance Tuning**: Optimize for your specific use case

## 📞 Support

- **DRP-AI Guide**: See `DRPAI_READY.md`
- **Detailed Deployment**: See `drpai_deployment_guide.md`
- **Model Architecture**: DRP-AI compatible, no custom layers

---

**🚀 Your FaceNet model is ready for RZ/V2L DRP-AI deployment!**