import tensorflow as tf
import tf2onnx
import onnx

def convert_to_onnx():
    """Convert the model to ONNX format for DRP-AI compatibility."""
    
    print("Converting model to ONNX...")
    
    onnx_path = "facenet_model.onnx"
    
    try:
        # Try SavedModel first, fallback to .h5
        if os.path.exists("facenet_savedmodel"):
            print("Using SavedModel format...")
            model_proto, _ = tf2onnx.convert.from_saved_model(
                "facenet_savedmodel",
                opset=11,
                output_path=onnx_path
            )
        else:
            print("Using .h5 format...")
            model = tf.keras.models.load_model("my_facenet_model.h5")
            model_proto, _ = tf2onnx.convert.from_keras(
                model,
                opset=11,
                output_path=onnx_path
            )
        
        print(f"✓ ONNX model saved as: {onnx_path}")
        
        # Verify the ONNX model
        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)
        print("✓ ONNX model verification passed")
        
        # Print model info
        print(f"Input shape: {onnx_model.graph.input[0].type.tensor_type.shape}")
        print(f"Output shape: {onnx_model.graph.output[0].type.tensor_type.shape}")
        
        print("\nNEXT STEP: Use DRP-AI Translator to convert ONNX to DRP-AI format")
        
    except Exception as e:
        print(f"Error during conversion: {e}")
        print("Make sure you have tf2onnx installed: pip install tf2onnx")

if __name__ == "__main__":
    convert_to_onnx()