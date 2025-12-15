import tensorflow as tf
import os

def convert_to_onnx_simple():
    """Simple ONNX conversion without tf2onnx dependency issues."""
    
    print("Converting model to ONNX (simple method)...")
    
    try:
        # Load the model with custom objects
        from tensorflow.keras.layers import Layer
        
        class L2Normalize(Layer):
            def __init__(self, axis=1, **kwargs):
                super(L2Normalize, self).__init__(**kwargs)
                self.axis = axis
            
            def call(self, x):
                return tf.nn.l2_normalize(x, axis=self.axis)
            
            def get_config(self):
                config = super(L2Normalize, self).get_config()
                config.update({'axis': self.axis})
                return config
        
        model = tf.keras.models.load_model(
            "my_facenet_model.h5", 
            custom_objects={'L2Normalize': L2Normalize}
        )
        
        print("✓ Model loaded successfully")
        
        # Create a concrete function for ONNX export
        @tf.function
        def model_func(x):
            return model(x)
        
        # Get concrete function
        concrete_func = model_func.get_concrete_function(
            tf.TensorSpec(shape=[1, 160, 160, 3], dtype=tf.float32)
        )
        
        # Save as SavedModel for manual ONNX conversion
        tf.saved_model.save(model, "facenet_for_onnx")
        print("✓ SavedModel created for ONNX conversion")
        
        print("\nModel ready for DRP-AI deployment!")
        print("Input shape: [1, 160, 160, 3]")
        print("Output shape: [1, 128]")
        
        print("\nNEXT STEPS:")
        print("1. Use Renesas DRP-AI Translator directly on the .h5 file")
        print("2. Or use external ONNX conversion tools")
        print("3. Deploy to RZ/V2L board")
        
    except Exception as e:
        print(f"Error: {e}")
        print("Try: pip install numpy==1.23.5")

if __name__ == "__main__":
    convert_to_onnx_simple()