import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # Force TensorFlow to use CPU

import tensorflow as tf
import numpy as np
import os
import glob
import tqdm
import imageio
from skimage.metrics import peak_signal_noise_ratio as PSNR, structural_similarity as SSIM
from model import RawFormer
from load_dataset import LoadDataSID  # Ensure this function loads SID test data correctly

# ✅ PixelShuffle for Post-Processing
def pixelshuffle(image, upscale_factor=2):
    return tf.nn.depth_to_space(image, upscale_factor)

# ✅ Define hyperparameters
opt = {
    'dataset': 'SID',  # Change this if using MCR
    'use_gpu': False,
    'gpu_id': '0',
    'model_size': 'S',  # Choose: 'S' (32), 'B' (48), 'L' (64)
}

# ✅ Set directories
save_weights_file = os.path.join('result', opt['dataset'], 'weights')
save_images_file = os.path.join('result', opt['dataset'], 'images')
save_csv_file = os.path.join('result', opt['dataset'], 'csv')

os.makedirs(save_images_file, exist_ok=True)
os.makedirs(save_csv_file, exist_ok=True)

# ✅ Load dataset paths
if opt['dataset'] == 'SID':
    test_input_paths = glob.glob(os.path.join('/home/ramya2313102/ramya/rawformer_new/dataset/Sony/short/1*_00_0.1s.ARW'))
    test_gt_paths = []
    for x in test_input_paths:
        test_gt_paths += glob.glob(os.path.join('/home/ramya2313102/ramya/rawformer_new/dataset/Sony/long/*' + x[-17:-12] + '*.ARW'))
    print('Test data: %d pairs' % len(test_input_paths))
    test_dataset = LoadDataSID(test_input_paths, test_gt_paths, training=False).batch(1).prefetch(tf.data.AUTOTUNE)

elif opt['dataset'] == 'MCR':
    test_c_path = np.load('Mono_Colored_RAW_Paired_DATASET/random_path_list/test/test_c_path.npy')
    test_rgb_path = np.load('Mono_Colored_RAW_Paired_DATASET/random_path_list/test/test_rgb_path.npy')
    print('Test data: %d pairs' % len(test_c_path))
    test_dataset = LoadDataMCR(test_c_path, test_rgb_path, training=False).batch(1).prefetch(tf.data.AUTOTUNE)

# ✅ Select model size
if opt['model_size'] == 'S':
    dim = 32
elif opt['model_size'] == 'B':
    dim = 48
else:
    dim = 64


# ✅ Initialize model
model = RawFormer(inp_channels=4, out_channels=12, dim=32, num_heads=[8,8,8,8], ffn_expansion_factor=2)

# ✅ Build the model first (required before loading weights)
dummy_input = tf.random.normal([1, 256, 256, 4])  # Adjust shape based on training data
model(dummy_input, training=False)  # Run a forward pass to initialize weights

# ✅ Load trained weights
model.load_weights(os.path.join(save_weights_file, f"model_best.weights.h5"))
print("✅ Loaded pretrained model weights")


# ✅ Run inference
psnr_vals, ssim_vals = [], []

for ii, (img_short, img_long) in enumerate(tqdm.tqdm(test_dataset, desc="Testing")):
    # ✅ Run inference
    pred_rgb = model(img_short, training=False)
    pred_rgb = tf.clip_by_value(pred_rgb, 0, 1)
    
    # ✅ Apply Pixel Shuffle to convert (256, 256, 12) → (512, 512, 3)
    pred_rgb = pixelshuffle(pred_rgb, upscale_factor=2)

    # ✅ Convert Tensors to NumPy arrays
    pred_rgb_np = (pred_rgb.numpy().squeeze() * 255).astype(np.uint8)
    rgb_gt_np = (img_long.numpy().squeeze() * 255).astype(np.uint8)

    # ✅ Compute PSNR and SSIM
    psnr = PSNR(pred_rgb_np, rgb_gt_np)
    ssim = SSIM(pred_rgb_np, rgb_gt_np, multichannel=True)
    
    print(f"Image {ii}: PSNR: {psnr:.4f}, SSIM: {ssim:.4f}")

    # ✅ Store PSNR & SSIM values
    psnr_vals.append(psnr)
    ssim_vals.append(ssim)

    # ✅ Save output images
    imageio.imwrite(os.path.join(save_images_file, f'e_best_{ii}_gt.jpg'), rgb_gt_np)
    imageio.imwrite(os.path.join(save_images_file, f'e_best_{ii}_psnr_{psnr:.4f}_ssim_{ssim:.4f}.jpg'), pred_rgb_np)

# ✅ Compute Average PSNR and SSIM
psnr_avg = np.mean(psnr_vals)
ssim_avg = np.mean(ssim_vals)

print(f"✅ Average PSNR: {psnr_avg:.4f}, Average SSIM: {ssim_avg:.4f}")

# ✅ Save results
np.savetxt(os.path.join(save_csv_file, 'test_metrics.csv'), np.column_stack((psnr_vals, ssim_vals)), delimiter=',', fmt='%s')

print("✅ Testing complete! Results saved.")

