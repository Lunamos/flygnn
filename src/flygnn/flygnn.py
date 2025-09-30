import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

from flygnn.connectome import ConnectomeDataset
from flygnn.utils import kl_diag_normals, RunningNorm, NeuronStateManager

class FlyGNN(pl.LightningModule):
    """
    Main model class that implements the connectome simulation.
    Integrates sensory processing, neural message passing, and motor output generation.
    """
    
    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        node_channels: int,
        hidden_channels: int,
        num_layers: int,
        decoder_hid_dim: int = 128,
        model_type: str = 'GraphSAGE',
        learning_rate: float = 1e-3,
        connectome_chche_dir: str = '../data/flygnn_cache',
        # Replace with your own cache path; absolute paths are recommended.
        neurons_file: str = '../data/node_df.csv', 
        # Replace with your own neuron/node dataframe path; absolute paths are recommended.
        connections_file: str = '../data/connections.csv', 
        # Replace with your own connections path; absolute paths are recommended.
    ):
        super().__init__()
        self.save_hyperparameters()

        # Save hyperparameter: learning_rate
        self.learning_rate = learning_rate
        self.node_channels = node_channels

        # Load ConnectomeDataset
        self.connectome_dataset = ConnectomeDataset(
            cached_dir=connectome_chche_dir,
            neurons_file=neurons_file,
            connections_file=connections_file
        )
        
        # Unpack brain_data in ConnectomeDataset
        self.brain_data = self.connectome_dataset.data
        
        afferent_mask=self.brain_data.afferent_mask
        efferent_mask=self.brain_data.efferent_mask
        intrinsic_mask=self.brain_data.intrinsic_mask
        self.register_buffer("edge_index", self.brain_data.edge_index)
        
        self.num_afferent = afferent_mask.sum().item()
        self.num_efferent = efferent_mask.sum().item()
        
        self.input_norm = RunningNorm(input_dims)

        self.encoder = nn.Sequential(
            nn.Linear(input_dims, node_channels * self.num_afferent),
            nn.ReLU()
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(node_channels * self.num_efferent, decoder_hid_dim),
            nn.ReLU()
        )
        
        self.decoder_mu_head = nn.Linear(decoder_hid_dim, output_dims)
        self.decoder_std_head = nn.Sequential(
            nn.Linear(decoder_hid_dim, output_dims),
            nn.ReLU()
        )

        # Initialize NeuronStateManager
        self.state_manager = NeuronStateManager(
            node_channels=node_channels,
            hidden_channels=hidden_channels,
            num_layers=num_layers,
            afferent_mask=afferent_mask,
            efferent_mask=efferent_mask,
            intrinsic_mask=intrinsic_mask,
            model_type=model_type,
        )
            
        init_tensor = torch.randn(self.brain_data.x.size(0), node_channels)
        self.node_init = nn.Parameter(init_tensor)

        self.register_buffer('_node_feat', self.node_init.clone(), persistent=False)
        self.reset()
        
    def reset(self):
        self._node_feat = self.node_init.clone()

    def step(self, input=None, init=False, enable_encoder_decoder=True):
        if init:
            self.reset()

        if input is None:
            brain_input = None
        elif enable_encoder_decoder:
            input = self.input_norm(input)
            brain_input = self.encoder(input)
            brain_input = brain_input.view(-1, self.node_channels)
        else:
            brain_input = input
            
        node_feat_new, brain_output = self.state_manager(
            x=self._node_feat,
            edge_index=self.edge_index,
            edge_weight=None, 
            edge_attr=self.edge_attr, 
            sensory_input=brain_input
        )
        
        # update node features
        with torch.no_grad():
            self._node_feat.copy_(node_feat_new.detach())
        
        # handle output
        if enable_encoder_decoder:
            brain_output = brain_output.view(self.num_efferent * self.node_channels)
            dec_out = self.decoder(brain_output)
            mu = self.decoder_mu_head(dec_out)
            std = self.decoder_std_head(dec_out)
            output = (mu, std)
        else:
            output = brain_output
            
        return output
    
    def forward(
        self,
        inputs: torch.Tensor,
    ):
        self.reset()
        
        # Get sequence length from inputs
        seq_len = inputs.size(0)
        inputs = self.input_norm(inputs)
        
        # get input sequence
        brain_input_seq = self.encoder(inputs)
        brain_input_seq = brain_input_seq.view(seq_len, -1, self.node_channels)
        
        # initialize output sequence
        brain_output_seq = torch.zeros((seq_len, self.num_efferent, self.node_channels), device=self.device)

        for t in range(seq_len):
            output_t = self.step(
                init=(t == 0),
                input=brain_input_seq[t, :, :],
                enable_encoder_decoder=False
            )
            brain_output_seq[t, :, :] = output_t.view(self.num_efferent, self.node_channels)
        
        # Decode motor outputs
        brain_output_seq = brain_output_seq.view(-1, self.num_efferent * self.node_channels)
        dec_out = self.decoder(brain_output_seq)  # [T, 2D]
        mu = self.decoder_mu_head(dec_out)
        std = self.decoder_std_head(dec_out)
        
        return mu, std
    
    def training_step(self, batch, batch_idx):
        inputs, targets = batch
        
        assert inputs.dim() == 3, "Inputs must be 3D tensor (batch, T, D)"
        assert targets.dim() == 4, "Targets must be 4D tensor (batch, 2, T, D)"
        
        inputs = inputs.squeeze(0)  # [T, D]
        targets = targets.squeeze(0)  # [2, T, D]

        # batch_size must be 1 during training
        if inputs.dim() == 3 and inputs.size(0) == 1:
            inputs = inputs.squeeze(0)
            if isinstance(targets, torch.Tensor) and targets.dim() == 3 and targets.size(0) == 1:
                targets = targets.squeeze(0)

        mu_s, std_s = self(inputs)           # [T, D], [T, D]
        mu_t = targets[0]
        std_t = targets[1]
        
        kl_loss = kl_diag_normals(mu_t, std_t, mu_s, std_s, reduce="mean")
        mu_mse_loss = F.mse_loss(mu_s, mu_t)
        std_mse_loss = F.mse_loss(std_s, std_t)
        
        gs = float(self.global_step)           # get gs from PyTorch Lightning
        mse_weight = 10 * max(0.0, 1.0 - gs / 100.0)

        loss = kl_loss + (mu_mse_loss + std_mse_loss * 0.1) * mse_weight

        self.log("train_loss", loss, prog_bar=True)

        self.log("train_kl_loss", kl_loss, prog_bar=True)
        self.log("train_mu_mse_loss", mu_mse_loss, prog_bar=True)
        self.log("train_std_mse_loss", std_mse_loss, prog_bar=True)
        
        lr = self.trainer.optimizers[0].param_groups[0]["lr"]
        self.log("lr", lr, prog_bar=True, logger=True)
        return loss
    
    def validation_step(self, batch, batch_idx):
        inputs, targets = batch
        
        assert inputs.dim() == 3, "Inputs must be 3D tensor (batch, T, D)"
        assert targets.dim() == 4, "Targets must be 4D tensor (batch, 2, T, D)"
        
        inputs = inputs.squeeze(0)  # [T, D]
        targets = targets.squeeze(0)  # [2, T, D]

        mu_s, std_s = self(inputs)
        mu_t = targets[0]
        std_t = targets[1]

        loss = kl_diag_normals(mu_t, std_t, mu_s, std_s, reduce="mean")
        self.log("val_loss", loss, prog_bar=True)
        self.log("hp_metric", loss)

    def configure_optimizers(self): # type: ignore
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.learning_rate)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5),
                "monitor": "val_loss",
                "frequency": 1,
            },
        }