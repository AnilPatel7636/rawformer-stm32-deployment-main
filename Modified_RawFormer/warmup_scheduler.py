import tensorflow as tf

class GradualWarmupScheduler(tf.keras.callbacks.Callback):
    """
    Gradually increases the learning rate from an initial low value to the base learning rate.
    
    Args:
        initial_lr (float): Initial learning rate.
        multiplier (float): The factor by which the final learning rate is increased.
        warmup_epochs (int): Number of epochs for warm-up.
        after_scheduler (tf.keras.callbacks.Callback, optional): Scheduler to use after warm-up (e.g., ReduceLROnPlateau).
    """

    def __init__(self, initial_lr, multiplier, warmup_epochs, after_scheduler=None):
        super(GradualWarmupScheduler, self).__init__()
        self.initial_lr = initial_lr
        self.multiplier = multiplier
        self.warmup_epochs = warmup_epochs
        self.after_scheduler = after_scheduler
        self.finished = False
        self.model = None  # Ensure model reference is set properly

    def set_model(self, model):
        """This method ensures that the model reference is set correctly before training starts."""
        self.model = model

    def on_epoch_begin(self, epoch, logs=None):
        if self.model is None:  # Ensure model is set
            raise ValueError("GradualWarmupScheduler: Model is not set. Callbacks must be added using model.fit()!")

        optimizer = self.model.optimizer  # Get optimizer instance
        base_lr = self.initial_lr * self.multiplier  # Final target LR

        if epoch < self.warmup_epochs:
            # Compute gradual LR increase
            warmup_lr = self.initial_lr + (base_lr - self.initial_lr) * (epoch / self.warmup_epochs)
            optimizer.learning_rate.assign(warmup_lr)  # Correct way to update LR in TF
            print(f"Epoch {epoch+1}: Warm-up Learning Rate = {warmup_lr:.6f}")
        
        elif not self.finished and self.after_scheduler:
            # Transition to after_scheduler
            self.finished = True
            print(f"Epoch {epoch+1}: Switching to after_scheduler")
            self.model.callbacks.append(self.after_scheduler)  # Add next scheduler to callbacks

    def on_epoch_end(self, epoch, logs=None):
        if self.after_scheduler and self.finished:
            self.after_scheduler.on_epoch_end(epoch, logs)
