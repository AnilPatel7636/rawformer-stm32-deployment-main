import tensorflow as tf
from tensorflow.keras.utils import plot_model
import numpy as np

# DepthwiseConvDownsample
class DepthwiseConvDownsample(tf.keras.layers.Layer):
    def __init__(self, in_channels, channel_multiplier):
        super(DepthwiseConvDownsample, self).__init__()
        self.depthwise = tf.keras.layers.DepthwiseConv2D(
            kernel_size=3, strides=2, padding="same", use_bias=False
        )
        self.pointwise = tf.keras.layers.Conv2D(
            filters=in_channels * channel_multiplier, kernel_size=1, strides=1, padding="same", use_bias=False
        )

    def call(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x

# CustomLayerNormalization
class CustomLayerNormalization(tf.keras.layers.Layer):
    def __init__(self, dim, epsilon=1e-6):
        super(CustomLayerNormalization, self).__init__()
        self.epsilon = epsilon
        self.gamma = tf.Variable(tf.ones([dim]), trainable=True, shape=(dim,))
        self.beta = tf.Variable(tf.zeros([dim]), trainable=True, shape=(dim,))

    @tf.function  # Ensures compatibility during conversion
    def call(self, x):
        # Compute mean and variance manually
        mean = tf.reduce_sum(x, axis=-1, keepdims=True) / tf.cast(tf.shape(x)[-1], tf.float32)
        variance = tf.reduce_sum(tf.square(x - mean), axis=-1, keepdims=True) / tf.cast(tf.shape(x)[-1], tf.float32)

        # Normalize
        x_normalized = (x - mean) / tf.sqrt(variance + self.epsilon)

        # Scale and shift
        return x_normalized * self.gamma[None, None, None, :] + self.beta[None, None, None, :]

# FeedForwardNetwork
class FeedForwardNetwork(tf.keras.layers.Layer):
    def __init__(self, in_dim, hidden_dim, out_dim, activation=tf.nn.gelu):
        super(FeedForwardNetwork, self).__init__()
        self.pointwise1 = tf.keras.layers.Conv2D(filters=hidden_dim, kernel_size=1, padding="same", use_bias=False)
        self.depthwise = tf.keras.layers.DepthwiseConv2D(kernel_size=3, padding="same", use_bias=False)
        self.pointwise2 = tf.keras.layers.Conv2D(filters=out_dim, kernel_size=1, padding="same", use_bias=False)
        self.activation = activation

    def call(self, x):
        x = self.pointwise1(x)
        x = self.depthwise(x)
        if self.activation is not None:
            x = self.activation(x)
        x = self.pointwise2(x)
        return x

# Attention
class Attention(tf.keras.layers.Layer):
    def __init__(self, dim, kernel_size=3, bias=True):
        super(Attention, self).__init__()
        self.qkv_conv = tf.keras.layers.Conv2D(
            filters=dim * 3, kernel_size=1, padding="same", use_bias=bias
        )
        self.global_pool = tf.keras.layers.GlobalAveragePooling2D(keepdims=True)
        self.attn_conv = tf.keras.layers.DepthwiseConv2D(
            kernel_size=kernel_size, padding="same", use_bias=False
        )
        self.project_out = tf.keras.layers.Conv2D(
            filters=dim, kernel_size=1, padding="same", use_bias=bias
        )
        self.scale = tf.Variable(1 / tf.sqrt(float(dim)), trainable=False, name="attention_scale")

    def call(self, x):
        #print(f"Input shape: {x.shape}")  # Debug input shape

        # Compute Q, K, V
        qkv = self.qkv_conv(x)  # Shape: (B, H, W, C*3)
        q, k, v = tf.split(qkv, num_or_size_splits=3, axis=-1)  # Split into Q, K, V
        #print(f"Q shape: {q.shape}, K shape: {k.shape}, V shape: {v.shape}")

        # Add global context to K
        global_context = self.global_pool(k)  # Shape: (B, 1, 1, C)
        k = k + global_context  # Add global context

        # Local attention using depthwise convolution
        interaction = q * k  # Element-wise multiplication
        interaction = self.attn_conv(interaction) * self.scale  # Local convolution and scaling
        #print(f"Interaction shape: {interaction.shape}")  # Debug interaction shape

        # Normalize across spatial dimensions
        b, h, w, c = tf.shape(interaction)[0], tf.shape(interaction)[1], tf.shape(interaction)[2], tf.shape(interaction)[3]
        interaction_reshaped = tf.reshape(interaction, [b, h * w, c])  # Flatten spatial dimensions
        attn_weights = tf.nn.softmax(interaction_reshaped, axis=1)  # Apply softmax
        attn_weights = tf.reshape(attn_weights, [b, h, w, c])  # Restore original shape
        #print(f"Attention weights shape: {attn_weights.shape}")  # Debug attention weights

        # Weighted sum with V
        attn_output = attn_weights * v  # Element-wise multiplication
        #print(f"Attention output shape: {attn_output.shape}")  # Debug final attention output

        # Project output
        return self.project_out(attn_output)


# TransformerBlock
class TransformerBlock(tf.keras.layers.Layer):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias=True):
        super(TransformerBlock, self).__init__()
        self.norm1 = CustomLayerNormalization(dim)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = CustomLayerNormalization(dim)
        self.ffn = FeedForwardNetwork(dim, dim * ffn_expansion_factor, dim)

    def call(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x

# ConvTransformer
class ConvTransformer(tf.keras.layers.Layer):
    def __init__(self, in_channel, num_heads=8, ffn_expansion_factor=2, bias=True):
        super(ConvTransformer, self).__init__()
        self.lrelu = tf.keras.layers.LeakyReLU(alpha=0.2)
        self.conv = tf.keras.layers.Conv2D(filters=in_channel, kernel_size=3, padding="same", activation=None)
        self.Transformer = TransformerBlock(dim=in_channel, num_heads=num_heads, ffn_expansion_factor=ffn_expansion_factor, bias=bias)
        self.channel_reduce = tf.keras.layers.Conv2D(filters=in_channel, kernel_size=1, padding="same", activation=None)
        self.Conv_out = tf.keras.layers.Conv2D(filters=in_channel, kernel_size=3, padding="same", activation=None)

    def call(self, x):
        conv = self.lrelu(self.conv(x))
        trans = self.Transformer(x)
        x = tf.concat([conv, trans], axis=-1)
        x = self.channel_reduce(x)
        return self.lrelu(self.Conv_out(x))

# RawFormer
class RawFormer(tf.keras.Model):
    def __init__(self, inp_channels, out_channels, dim, num_heads, ffn_expansion_factor):
        super(RawFormer, self).__init__()
        self.embedding = tf.keras.layers.Conv2D(filters=dim, kernel_size=3, strides=1, padding="same")
        self.conv_tran1 = ConvTransformer(dim, num_heads[0], ffn_expansion_factor)
        self.down1 = DepthwiseConvDownsample(dim, channel_multiplier=2)
        self.conv_tran2 = ConvTransformer(dim * 2, num_heads[1], ffn_expansion_factor)
        self.down2 = DepthwiseConvDownsample(dim * 2, channel_multiplier=2)
        self.conv_tran3 = ConvTransformer(dim * 4, num_heads[2], ffn_expansion_factor)
        self.down3 = DepthwiseConvDownsample(dim * 4, channel_multiplier=2)
        self.conv_tran4 = ConvTransformer(dim * 8, num_heads[3], ffn_expansion_factor)

        # Upsampling layers
        self.up1 = tf.keras.layers.Conv2DTranspose(
            filters=dim * 4, kernel_size=2, strides=2, padding="same", use_bias=False
        )
        self.channel_reduce1 = tf.keras.layers.Conv2D(
            filters=dim * 4, kernel_size=1, strides=1, padding="same", use_bias=True
        )
        self.conv_tran5 = ConvTransformer(dim * 4, num_heads=num_heads[2], ffn_expansion_factor=ffn_expansion_factor)

        self.up2 = tf.keras.layers.Conv2DTranspose(
            filters=dim * 2, kernel_size=2, strides=2, padding="same", use_bias=True
        )
        self.channel_reduce2 = tf.keras.layers.Conv2D(
            filters=dim * 2, kernel_size=1, strides=1, padding="same", use_bias=True
        )
        self.conv_tran6 = ConvTransformer(dim * 2, num_heads=num_heads[1], ffn_expansion_factor=ffn_expansion_factor)

        self.up3 = tf.keras.layers.Conv2DTranspose(
            filters=dim, kernel_size=2, strides=2, padding="same", use_bias=True
        )
        self.channel_reduce3 = tf.keras.layers.Conv2D(
            filters=dim, kernel_size=1, strides=1, padding="same", use_bias=True
        )
        self.conv_tran7 = ConvTransformer(dim, num_heads=num_heads[0], ffn_expansion_factor=ffn_expansion_factor)

        # **Final Output Convolution**
        self.conv_out = tf.keras.layers.Conv2D(
            filters=out_channels,  # ✅ Produces 12 channels before Pixel Shuffle
            kernel_size=3,
            strides=1,
            padding="same",
            use_bias=True
        )
        self.lrelu = tf.keras.layers.LeakyReLU(alpha=0.2)



    def call(self, x):
        #print(f"Input shape: {x.shape}")  # Debug input shape
        x = self.embedding(x)
        #print(f"After embedding shape: {x.shape}")
        conv_tran1 = self.conv_tran1(x)
        #print(f"After conv_tran1 shape: {conv_tran1.shape}")
        pool1 = self.down1(conv_tran1)
        #print(f"After down1 shape: {pool1.shape}")
        conv_tran2 = self.conv_tran2(pool1)
        #print(f"After conv_tran2 shape: {conv_tran2.shape}")
        pool2 = self.down2(conv_tran2)
        #print(f"After down2 shape: {pool2.shape}")
        conv_tran3 = self.conv_tran3(pool2)
        #print(f"After conv_tran3 shape: {conv_tran3.shape}")
        pool3 = self.down3(conv_tran3)
        #print(f"After down3 shape: {pool3.shape}")

        conv_tran4 = self.conv_tran4(pool3)
        #print(f"After conv_tran4 shape: {conv_tran4.shape}")

        # First upsampling and concatenation
        up1 = self.up1(conv_tran4)  # Upsample conv_tran4
        #print(f"After up1 shape: {up1.shape}")

        concat1 = tf.concat([up1, conv_tran3], axis=-1)  # Concatenate along channel axis
        #print(f"After concat1 shape: {concat1.shape}")
        concat1 = self.channel_reduce1(concat1)  # Reduce channels
        #print(f"After channel_reduce1 shape: {concat1.shape}")
        conv_tran5 = self.conv_tran5(concat1)  # ConvTransformer block
        #print(f"After conv_tran5 shape: {conv_tran5.shape}")

        # Second upsampling and concatenation
        up2 = self.up2(conv_tran5)  # Upsample
        #print(f"After up2 shape: {up2.shape}")
        concat2 = tf.concat([up2, conv_tran2], axis=-1)  # Concatenate
        #print(f"After concat2 shape: {concat2.shape}")
        concat2 = self.channel_reduce2(concat2)  # Reduce channels
        #print(f"After channel_reduce2 shape: {concat2.shape}")
        conv_tran6 = self.conv_tran6(concat2)  # ConvTransformer block
        #print(f"After conv_tran6 shape: {conv_tran6.shape}")

        # Third upsampling and concatenation
        up3 = self.up3(conv_tran6)  # Upsample
        #print(f"After up3 shape: {up3.shape}")
        concat3 = tf.concat([up3, conv_tran1], axis=-1)  # Concatenate
        #print(f"After concat3 shape: {concat3.shape}")
        concat3 = self.channel_reduce3(concat3)  # Reduce channels
        #print(f"After channel_reduce3 shape: {concat3.shape}")
        conv_tran7 = self.conv_tran7(concat3)  # ConvTransformer block
        #print(f"After conv_tran7 shape: {conv_tran7.shape}")

        # Final output convolution
        conv_out = self.conv_out(conv_tran7)
        conv_out = tf.nn.leaky_relu(conv_out)
        #print(f"After conv_out shape: {conv_out.shape}")

        return conv_out


if __name__ == "__main__":
    # Create an instance of RawFormer
    model = RawFormer(inp_channels=4, out_channels=12, dim=32, num_heads=[8,8,8,8], ffn_expansion_factor=2)

    # Generate a random input tensor for shape analysis
    sample_input = tf.random.normal([1, 256, 256, 4])  # (batch_size, height, width, channels)

    # Forward pass to build model
    model(sample_input, training=False)

    # Print model summary
    model.summary()

    # Save the model architecture diagram
    plot_model(model, to_file="model_architecture.png", show_shapes=True, show_layer_names=True)

    # Compute total trainable parameters
    total_params = sum(np.prod(v.shape) for v in model.trainable_variables)
    print(f"\nTrainable parameters: {total_params:,}")

    # Compute total parameters (including non-trainable ones)
    total_params_all = sum(np.prod(v.shape) for v in model.variables)
    print(f"\nTotal parameters: {total_params_all:,}")


