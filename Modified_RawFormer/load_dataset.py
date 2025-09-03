import tensorflow as tf
import rawpy
import numpy as np
import tqdm
import random
import os
import glob


def image_read_SID(short_expo_files, long_expo_files):
    """
    Load image data into CPU RAM.
    Input: (short exposure images' path list, long exposure images' path list)
    Output: datalist (short_list, long_list)
    """
    short_list = []
    long_list = []

    for i in tqdm.tqdm(range(len(short_expo_files))):

        raw = rawpy.imread(short_expo_files[i])
        img_short = raw.raw_image_visible.copy()
        raw.close()
        short_list.append(img_short)

        raw = rawpy.imread(long_expo_files[i])
        img_long = raw.postprocess(use_camera_wb=True, half_size=False, no_auto_bright=True, output_bps=16).copy()
        raw.close()
        long_list.append(img_long)

    return short_list, long_list


def pixel_unshuffle(image, downscale_factor=2):
    """
    TensorFlow equivalent of PyTorch's PixelUnshuffle.
    Ensures the input is 4D before applying space_to_depth.
    
    Input: (H, W, C) or (1, H, W, C)
    Output: (H/downscale_factor, W/downscale_factor, C * downscale_factor^2)
    """
    image = tf.convert_to_tensor(image, dtype=tf.float32)  # Ensure it's a TensorFlow tensor

    if len(image.shape) == 3:  # Convert to 4D if needed
        image = tf.expand_dims(image, axis=0)  # Add batch dimension (1, H, W, C)
    elif len(image.shape) < 3:  # Handle unexpected scalars
        raise ValueError(f"Unexpected shape in pixel_unshuffle: {image.shape}. Expected (H, W, C)")

    output = tf.nn.space_to_depth(image, block_size=downscale_factor)

    return tf.squeeze(output, axis=0)  # Remove batch dimension after processing



class LoadDataSID(tf.data.Dataset):
    """Loads the SID dataset using TensorFlow"""

    def __new__(cls, short_expo_files, long_expo_files, patch_size=512, training=True):
        dataset = tf.data.Dataset.from_generator(
            lambda: cls.load_dataset(short_expo_files, long_expo_files, patch_size, training),
            output_signature=(
                tf.TensorSpec(shape=(None, None, 4), dtype=tf.float32),  # Updated to match PixelUnshuffle output
                tf.TensorSpec(shape=(None, None, 3), dtype=tf.float32),  # Long-exposure image is 3-channel
            )
        )
        return dataset

    @staticmethod
    def load_dataset(short_expo_files, long_expo_files, patch_size, training):
        short_list, long_list = image_read_SID(short_expo_files, long_expo_files)

        for idx in range(len(short_list)):
            img_short = short_list[idx]
            img_long = long_list[idx]

            H, W = img_short.shape

            # Ensure img_short has channel dimension
            img_short = np.expand_dims(img_short, axis=-1)  # Shape: (H, W, 1)

            # Ensure img_long is 3D
            if len(img_long.shape) == 2:
                img_long = np.expand_dims(img_long, axis=-1)  # Shape: (H, W, 1)

            # If training, crop images
            if training:
                i = random.randint(0, (H - patch_size - 2) // 2) * 2
                j = random.randint(0, (W - patch_size - 2) // 2) * 2

                img_short_crop = img_short[i:i + patch_size, j:j + patch_size, :]
                img_long_crop = img_long[i:i + patch_size, j:j + patch_size, :]

                # Apply random flipping
                if random.randint(0, 100) > 50:
                    img_short_crop = np.fliplr(img_short_crop).copy()
                    img_long_crop = np.fliplr(img_long_crop).copy()

                if random.randint(0, 100) < 20:
                    img_short_crop = np.flipud(img_short_crop).copy()
                    img_long_crop = np.flipud(img_long_crop).copy()
            else:
                img_short_crop = img_short
                img_long_crop = img_long

            # Print shape before passing to pixel_unshuffle
            #print(f"Shape before pixel_unshuffle: {img_short_crop.shape}")

            # Convert to TensorFlow tensors
            img_short_crop = tf.convert_to_tensor(img_short_crop, dtype=tf.float32)
            img_long_crop = tf.convert_to_tensor(img_long_crop, dtype=tf.float32)

            # Apply Pixel Unshuffle
            img_short_crop = pixel_unshuffle(img_short_crop, downscale_factor=2)

            # Normalize images using TensorFlow functions
            ap = 300 if long_expo_files[idx][-7] == '3' else 100
            img_short_crop = tf.math.maximum(img_short_crop - 512, 0) / (16383 - 512) * ap
            img_long_crop = img_long_crop / 65535.0

            yield img_short_crop, img_long_crop
