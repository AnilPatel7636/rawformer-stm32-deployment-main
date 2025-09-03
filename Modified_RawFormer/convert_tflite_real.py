import tensorflow as tf
import numpy as np
import os
from model import RawFormer

# ✅ Load preprocessed representative dataset
save_data_path = "representative_data.npy"
quantized_model_path = "model_int8_real.tflite"

# ✅ Load preprocessed data
representative_data = np.load(save_data_path, allow_pickle=True)

# ✅ Debug: Print the first sample shape before feeding into quantization
print(f"[DEBUG] First Sample in Representative Dataset: {representative_data[0].shape}")

# ✅ Function to Provide Representative Dataset
def representative_dataset():
    for img_short_fp32 in representative_data:
        tensor_data = tf.convert_to_tensor(img_short_fp32, dtype=tf.float32)

        # ✅ Debug: Print shape before yielding
        print(f"[DEBUG] Feeding Sample Shape to Quantization: {tensor_data.shape}")

        yield [tensor_data]

# ✅ Load and Build Model (Match Training Input & Output Shapes)
model = RawFormer(inp_channels=4, out_channels=12, dim=32, num_heads=[8,8,8,8], ffn_expansion_factor=2)

# ✅ Initialize model with a dummy forward pass
dummy_input = tf.random.normal([1, 256, 256, 4])  # Match input shape after Pixel Unshuffle
model(dummy_input, training=False)

# ✅ Load trained weights
model.load_weights("result/SID/weights/model_best.weights.h5")
print("✅ Model Loaded and Initialized")

# ✅ Convert Model to Fully Quantized TFLite Model
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset  # Load preprocessed data
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]

# ✅ Keep Inputs as FLOAT32 to Avoid Resizing Issues
converter.inference_input_type = tf.float32  # Keep input in FLOAT32
converter.inference_output_type = tf.int8  # Output remains INT8

# ✅ Convert and Save Quantized Model
tflite_model = converter.convert()
with open(quantized_model_path, "wb") as f:
    f.write(tflite_model)

print(f"✅ Full Integer Quantized Model Saved: {quantized_model_path}")

# ✅ Verify Model Loading
interpreter = tf.lite.Interpreter(model_path=quantized_model_path)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print(f"✅ Model Loaded. Input Shape: {input_details[0]['shape']}, Input Type: {input_details[0]['dtype']}")
print(f"✅ Output Shape: {output_details[0]['shape']}, Output Type: {output_details[0]['dtype']}")

