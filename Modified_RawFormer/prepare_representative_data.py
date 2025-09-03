import tensorflow as tf
import numpy as np
import os
import glob
from model import RawFormer
from load_dataset import LoadDataSID  # Ensure dataset loader is implemented in TF

# ✅ Define paths
save_data_path = "representative_data.npy"
quantized_model_path = "model_int8_real.tflite"
patch_size = 512  # Ensure consistency with training

# ✅ Load dataset paths (Using Training Inputs Instead of Test Inputs)
train_input_paths = glob.glob(os.path.join('/home/ramya2313102/ramya/rawformer_new/dataset/Sony/short/0*_00_0.1s.ARW')) + \
                    glob.glob(os.path.join('/home/ramya2313102/ramya/rawformer_new/dataset/Sony/short/2*_00_0.1s.ARW'))

train_gt_paths = []
for x in train_input_paths:
    train_gt_paths += glob.glob(os.path.join('/home/ramya2313102/ramya/rawformer_new/dataset/Sony/long/*' + x[-17:-12] + '*.ARW'))

# ✅ Load dataset (Now using training inputs)
train_dataset = LoadDataSID(train_input_paths, train_gt_paths, patch_size=patch_size, training=True).batch(1)

# ✅ Debugging: Print first sample shape
for img_short, _ in train_dataset.take(1):
    print(f"[DEBUG] First Sample in Dataset Shape (Before Saving): {img_short.shape}")

# ✅ Collect Representative Data
representative_data = []

for img_short, _ in train_dataset.take(100):  # Use 100 real training images
    img_short_fp32 = tf.cast(img_short * 255, dtype=tf.float32)  # Convert to FP32
    representative_data.append(img_short_fp32.numpy())  # Convert to NumPy and store

    # ✅ Debugging: Print shape of each sample being saved
    print(f"[DEBUG] Saving Sample Shape: {img_short_fp32.shape}")

# ✅ Save the dataset
np.save(save_data_path, representative_data)
print(f"✅ Representative dataset saved at {save_data_path}")

