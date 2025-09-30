import os
import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import ModelCheckpoint
from datetime import datetime

from flygnn.flygnn import FlyGNN
from flygnn.utils import ImitationDataModule

LOG_DIR = "logs/imitation/test_0"  # <-- replace with your preferred log directory

def train_model():
    # Hyperparameters
    learning_rate = 1e-4
    node_channels = 16
    hidden_channels = 16
    num_layers = 4

    # Model and dataset
    model = FlyGNN(
        input_dims=1253,
        output_dims=59,
        node_channels=node_channels,
        hidden_channels=hidden_channels,
        num_layers=num_layers,
        model_type="GraphSAGE",
        learning_rate=learning_rate,
    )

    data_module = ImitationDataModule(
        # Replace these paths with actual dataset files
        input_path="path/to/your/input.npy",   # <-- replace with actual imitation input trajectory .npy file
        output_path="path/to/your/output.npy", # <-- replace with actual imitation output trajectory .npy file
        batch_size=1,
        num_workers=8,
    )
    data_module.setup()

    # Logs & checkpoints
    time_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger = TensorBoardLogger(LOG_DIR, name=f"training_{time_tag}")
    checkpoint_callback = ModelCheckpoint(
        dirpath=os.path.join(logger.log_dir, "checkpoints"),
        filename="{epoch}-{val_loss:.2f}",
        monitor="val_loss",
        mode="min",
        save_top_k=2,
    )

    # Trainer configuration
    trainer = pl.Trainer(
        max_epochs=100,
        accelerator="gpu",
        devices=[0],  # <-- replace with available GPU IDs, e.g. [0] or [0,1]
        logger=logger,
        callbacks=[checkpoint_callback],
        num_sanity_val_steps=0,
        log_every_n_steps=10,
        accumulate_grad_batches=4,
        gradient_clip_val=2.0,
        enable_progress_bar=True,
    )

    trainer.fit(model, datamodule=data_module)

if __name__ == "__main__":
    os.makedirs("logs/imitation", exist_ok=True)
    train_model()