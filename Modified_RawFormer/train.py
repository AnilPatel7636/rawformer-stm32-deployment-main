import tensorflow as tf
import numpy as np
import os
import time
import datetime
import glob
import tqdm
from warmup_scheduler import GradualWarmupScheduler  # Fixed Warmup Scheduler
from model import RawFormer  # Ensure `RawFormer` is implemented in TF
from load_dataset import LoadDataSID  # Ensure dataset loader is implemented in TF
from skimage.metrics import peak_signal_noise_ratio as PSNR

#print("Num GPUs Available:", len(tf.config.list_physical_devices('GPU')))

gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    print(f"✅ GPU is available: {gpus}")
    try:
        # Set memory growth for GPUs to prevent OOM errors
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)
else:
    print("⚠️ No GPU detected! Training will run on CPU.")

# ✅ PixelShuffle for Post-Processing
def pixelshuffle(image, upscale_factor=2):
    return tf.nn.depth_to_space(image, upscale_factor)

# ✅ Define hyperparameters
opt = {
    'batch_size': 1,  # Batch size
    'dataset': 'SID',  # Dataset name
    'patch_size': 512,  # Image patch size
    'model_size': 'S',  # Model size (Small, Base, Large)
    'epochs': 102,  # Total training epochs
    'base_lr': 1e-4,  # Base learning rate
}

# ✅ Create directories for saving results
save_weights_file = os.path.join('result', opt['dataset'], 'weights')
save_images_file = os.path.join('result', opt['dataset'], 'images')
save_csv_file = os.path.join('result', opt['dataset'], 'csv')
tb_log_dir = os.path.join('result', opt['dataset'], 'logs')

os.makedirs(save_weights_file, exist_ok=True)
os.makedirs(save_images_file, exist_ok=True)
os.makedirs(save_csv_file, exist_ok=True)
os.makedirs(tb_log_dir, exist_ok=True)

# ✅ Load dataset paths
if opt['dataset'] == 'SID':
    train_input_paths = glob.glob(os.path.join('/home/ramya2313102/ramya/rawformer_new/dataset/Sony/short/0*_00_0.1s.ARW')) + glob.glob(os.path.join('/home/ramya2313102/ramya/rawformer_new/dataset/Sony/short/2*_00_0.1s.ARW'))
    train_gt_paths = []
    for x in train_input_paths:
        train_gt_paths += glob.glob(os.path.join('/home/ramya2313102/ramya/rawformer_new/dataset/Sony/long/*' + x[-17:-12] + '*.ARW'))

    test_input_paths = glob.glob(os.path.join('/home/ramya2313102/ramya/rawformer_new/dataset/Sony/short/1*_00_0.1s.ARW'))
    test_gt_paths = []
    for x in test_input_paths:
        test_gt_paths += glob.glob(os.path.join('/home/ramya2313102/ramya/rawformer_new/dataset/Sony/long/*' + x[-17:-12] + '*.ARW'))

    # ✅ Load data
    train_dataset = LoadDataSID(train_input_paths, train_gt_paths, patch_size=opt['patch_size'], training=True)
    test_dataset = LoadDataSID(test_input_paths, test_gt_paths, patch_size=opt['patch_size'], training=False)

# ✅ Create TensorFlow datasets
train_dataset = train_dataset.batch(opt['batch_size']).shuffle(1000).prefetch(tf.data.AUTOTUNE)
test_dataset = test_dataset.batch(opt['batch_size']).prefetch(tf.data.AUTOTUNE)

for img_short, _ in train_dataset.take(1):
    print(f"[DEBUG] First Sample in Dataset Shape (Before Saving): {img_short.shape}")

# ✅ Select model size
if opt['model_size'] == 'S':
    dim = 32
elif opt['model_size'] == 'B':
    dim = 48
else:
    dim = 64

# ✅ Initialize model
model = RawFormer(inp_channels=4, out_channels=12, dim=32, num_heads=[8,8,8,8], ffn_expansion_factor=2)
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=opt['base_lr']),
              loss=tf.keras.losses.MeanAbsoluteError())

# ✅ Warmup Scheduler Fix
warmup_epochs = 20
scheduler_cosine = tf.keras.optimizers.schedules.CosineDecay(opt['base_lr'], opt['epochs'] - warmup_epochs, alpha=1e-5)
warmup_scheduler = GradualWarmupScheduler(initial_lr=opt['base_lr'], multiplier=1, warmup_epochs=warmup_epochs)

# ✅ Set model reference in warmup scheduler
warmup_scheduler.set_model(model)

# ✅ TensorBoard for logging
tensorboard_callback = tf.keras.callbacks.TensorBoard(log_dir=tb_log_dir)

# ✅ Load pre-trained weights if required
use_pretrain = False
if use_pretrain:
    # 🔑 Build the model first (Initialize the model weights)
    dummy_input = tf.random.normal([1, 256, 256, 4])  # Adjust shape if needed
    model(dummy_input, training=False)  # Run a forward pass to initialize weights

    # 🔑 Load weights from the previous checkpoint
    model.load_weights(os.path.join(save_weights_file, 'model_100.weights.h5'))
    print("✅ Loaded pretrained weights from model_100.weights.h5")


# ✅ Training loop
best_psnr = 0
best_epoch = 0

for epoch in range(opt['epochs']):
    epoch_start_time = time.time()
    epoch_loss = 0

    # ✅ Training Step
    for img_short, img_long in tqdm.tqdm(train_dataset, desc=f"Training Epoch {epoch+1}"):
        with tf.GradientTape() as tape:
            pred_rgb = model(img_short, training=True)
            pred_rgb = tf.clip_by_value(pred_rgb, 0, 1)

            # ✅ Apply PixelShuffle (depth_to_space) to match target shape (512, 512, 3)
            pred_rgb = tf.nn.depth_to_space(pred_rgb, block_size=2)  # Converts (256, 256, 12) → (512, 512, 3)

            # ✅ Compute loss
            loss = tf.keras.losses.MeanAbsoluteError()(pred_rgb, img_long)

        gradients = tape.gradient(loss, model.trainable_variables)
        model.optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        epoch_loss += loss.numpy()

    # ✅ Apply warmup scheduler
    warmup_scheduler.on_epoch_begin(epoch)

    # ✅ Validation Step
    psnr_vals = []
    for img_short, img_long in tqdm.tqdm(test_dataset, desc="Validating"):
        pred_rgb = model(img_short, training=False)
        pred_rgb = tf.clip_by_value(pred_rgb, 0, 1)
        pred_rgb = pixelshuffle(pred_rgb, upscale_factor=2)

        # ✅ Compute PSNR
        psnr = PSNR((img_long.numpy() * 255).astype(np.uint8), (pred_rgb.numpy() * 255).astype(np.uint8))
        psnr_vals.append(psnr)

    psnr_avg = np.mean(psnr_vals)

    if psnr_avg > best_psnr:
        best_psnr = psnr_avg
        best_epoch = epoch
        model.save_weights(os.path.join(save_weights_file, "model_best.weights.h5"))
        #model.save(os.path.join(save_weights_file, "model_best"), save_format="tf")


    print(f"Epoch {epoch+1}/{opt['epochs']} - Loss: {epoch_loss:.4f} - PSNR: {psnr_avg:.2f} - Best PSNR: {best_psnr:.2f}")

    # ✅ Save final model
    if epoch == opt['epochs'] - 1:
        model.save_weights(os.path.join(save_weights_file, f"model_{epoch+1}.weights.h5"))
        #model.save(os.path.join(save_weights_file, "model_{epoch+1}"), save_format="tf")


    # ✅ Log to TensorBoard
    with tf.summary.create_file_writer(tb_log_dir).as_default():
        tf.summary.scalar("Train Loss", epoch_loss, step=epoch)
        tf.summary.scalar("Validation PSNR", psnr_avg, step=epoch)

print(f"✅ Training complete. Best PSNR: {best_psnr:.2f} at Epoch {best_epoch+1}")
