# DRP-AI Deployment Guide for RZ/V2L

## Step 1: Install Required Tools
```bash
pip install tf2onnx onnx
```

## Step 2: Train DRP-AI Compatible Model
```bash
python train_facenet.py
```
This creates:
- `my_facenet_model.h5` (for testing)
- `facenet_savedmodel/` (for ONNX conversion)

## Step 3: Convert to ONNX
```bash
python convert_to_onnx.py
```
This creates: `facenet_model.onnx`

## Step 4: DRP-AI Translator Setup
1. Download DRP-AI Translator from Renesas
2. Install on Windows/Linux development machine
3. Ensure RZ/V2L SDK is installed

## Step 5: Convert ONNX to DRP-AI
```bash
# Using DRP-AI Translator (example command)
drp-ai-translator -i facenet_model.onnx -o facenet_drpai -t rzv2l
```

## Step 6: Deploy to RZ/V2L Board
1. Copy generated DRP-AI files to board
2. Use DRP-AI runtime API in your C++ application
3. Load model and run inference

## Model Specifications for DRP-AI:
- **Input**: 160x160x3 RGB image
- **Output**: 128-dimensional embedding vector
- **Quantization**: INT8 (handled by DRP-AI Translator)
- **Performance**: ~30-50 FPS on RZ/V2L DRP-AI

## Key Changes Made for DRP-AI Compatibility:
1. ✅ Removed Lambda layers
2. ✅ Used standard Keras normalization
3. ✅ SavedModel export for ONNX conversion
4. ✅ Compatible layer operations only

## Troubleshooting:
- If ONNX conversion fails: Check TensorFlow version compatibility
- If DRP-AI Translator fails: Verify opset version (use opset 11)
- Performance issues: Ensure INT8 quantization is enabled