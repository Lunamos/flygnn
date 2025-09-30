import numpy as np
import torch
import torch.nn as nn
from torch_geometric.nn.models.basic_gnn import GCN, GraphSAGE, GIN, GAT, PNA, EdgeCNN
from torch.utils.data import DataLoader, random_split, TensorDataset
import pytorch_lightning as pl
from typing import Optional

class NeuronStateManager(nn.Module):
    """
    Manages the state updates of neurons, including sensory input processing
    and motor output collection.
    """
    
    def __init__(
        self,
        node_channels: int,
        hidden_channels: int,
        num_layers: int,
        afferent_mask: torch.Tensor,
        efferent_mask: torch.Tensor,
        intrinsic_mask: torch.Tensor,
        model_type: str = 'GraphSAGE',
    ):
        """
        Initialize the neuron state manager.
        
        Args:
            node_channels: Dimension of node features
            hidden_channels: Dimension of hidden features
            num_layers: Number of message passing layers
            afferent_mask: Boolean mask for afferent (sensory input) neurons
            efferent_mask: Boolean mask for efferent (motor output) neurons
            intrinsic_mask: Boolean mask for intrinsic (internal) neurons
        """
        super().__init__()
        
        self.node_channels = node_channels
        
        # Register masks as buffers (non-trainable)
        self.afferent_mask: torch.Tensor
        self.efferent_mask: torch.Tensor
        self.intrinsic_mask: torch.Tensor

        self.register_buffer('afferent_mask', afferent_mask)
        self.register_buffer('efferent_mask', efferent_mask)
        self.register_buffer('intrinsic_mask', intrinsic_mask)
        
        # Input gate for afferent neurons
        self.input_gate = nn.Sequential(
            nn.Linear(node_channels * 2, node_channels), 
            nn.Tanh(),
        )
        
        # Initialize message passing model
        if model_type == "GCN":
            self.message_passing = GCN(node_channels, hidden_channels, num_layers, node_channels)
        elif model_type == "GraphSAGE":
            self.message_passing = GraphSAGE(node_channels, hidden_channels, num_layers, node_channels)
        elif model_type == "GIN":
            self.message_passing = GIN(node_channels, hidden_channels, num_layers, node_channels)
        elif model_type == "GAT":
            self.message_passing = GAT(node_channels, hidden_channels, num_layers, node_channels)
        elif model_type == "PNA":
            self.message_passing = PNA(node_channels, hidden_channels, num_layers, node_channels, aggregators=["mean", "min", "max", "std"], scalers=["identity", "amplification", "attenuation"], deg=torch.tensor([1, 2, 4, 8, 16], dtype=torch.float))
        elif model_type == "EdgeCNN":
            self.message_passing = EdgeCNN(node_channels, hidden_channels, num_layers, node_channels)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
        edge_attr: Optional[torch.Tensor] = None,
        sensory_input: Optional[torch.Tensor] = None,
    ):

        # Update afferent neurons with sensory input if provided
        if sensory_input is not None:
            num_afferent, brain_node_channels = sensory_input.shape
            
            # Shape Check
            assert num_afferent == self.afferent_mask.sum().item(), \
                f"Mismatch in number of afferent neurons: {num_afferent} vs {self.afferent_mask.sum().item()}, shape of sensory_input: {sensory_input.shape}"
            assert brain_node_channels == self.node_channels, \
                f"Mismatch in brain input dimension: {brain_node_channels} vs {self.node_channels}"
            
            afferent_states = x[self.afferent_mask, :]  # [num_afferent, node_channels]
            gate_input = torch.cat([afferent_states, sensory_input], dim=-1)  # [num_afferent, node_channels * 2]
            updated_afferent_states = self.input_gate(gate_input)  # [num_afferent, node_channels]
            x = x.clone()
            x[self.afferent_mask, :] = updated_afferent_states  # Directly map the updated states back to x

        # Perform message passing
        x_new = self.message_passing(x = x, edge_index = edge_index, edge_weight = edge_weight, edge_attr = edge_attr)
        motor_output = x_new[self.efferent_mask, :]
        
        return x_new, motor_output

def kl_diag_normals(mu_t, std_t, mu_s, std_s, reduce: str = "mean"):
    """
    KL( N(mu_t, std_t^2) || N(mu_s, std_s^2) ) for diagonal Gaussians.
    All inputs are std, not log_std.

    Args:
        mu_t, std_t: target mean/std
        mu_s, std_s: student mean/std
        reduce: "mean" or "none"

    Returns:
        KL divergence (scalar if reduce="mean")
    """
    std_t = torch.clamp(std_t, min=1e-6)
    std_s = torch.clamp(std_s, min=1e-6)

    log_std_t = torch.log(std_t)
    log_std_s = torch.log(std_s)

    var_t = std_t ** 2
    var_s = std_s ** 2

    term1 = log_std_s - log_std_t
    term2 = (var_t + (mu_t - mu_s) ** 2) / (2.0 * var_s)
    kl = term1 + term2 - 0.5
    kl = kl.sum(dim=-1)
    
    if reduce == "mean":
        return kl.mean()
    elif reduce == "none":
        return kl
    else:
        raise ValueError(f"Unknown reduce: {reduce}")
    
class RunningNorm(nn.Module):
    """
    Normalize inputs using running mean/variance (like VecNormalize in RL).
    Works with any batch size (even 1), unlike BatchNorm.
    """
    def __init__(self, input_dim, eps=1e-5):
        super().__init__()
        
        self.count: torch.Tensor
        self.mean: torch.Tensor
        self.var: torch.Tensor
        
        self.register_buffer("count", torch.tensor(eps))
        self.register_buffer("mean", torch.zeros(input_dim))
        self.register_buffer("var", torch.ones(input_dim))

    def forward(self, x):
        if self.training:
            batch_mean = x.mean(dim=0)
            batch_var = x.var(dim=0, unbiased=False)
            batch_count = x.size(0)

            total_count = self.count + batch_count
            delta = batch_mean - self.mean
            new_mean = self.mean + delta * batch_count / total_count
            m_a = self.var * self.count
            m_b = batch_var * batch_count
            M2 = m_a + m_b + delta.pow(2) * self.count * batch_count / total_count
            new_var = M2 / total_count

            self.mean.data.copy_(new_mean)
            self.var.data.copy_(new_var)
            self.count.data.copy_(total_count)

        return (x - self.mean) / (self.var.sqrt() + 1e-8)
    
class ImitationDataModule(pl.LightningDataModule):
    def __init__(self, input_path: str, output_path: str, batch_size: int = 1, num_workers: int = 8):
        super().__init__()
        self.input_path = input_path
        self.output_path = output_path
        self.batch_size = batch_size
        self.num_workers = num_workers

    def setup(self, stage=None):
        inputs = np.load(self.input_path)  # shape: (N, T, input_dim)
        output_mean, output_std = np.load(self.output_path, allow_pickle=True)  # shape: (N, T, output_dim)
        assert inputs.shape[0] == output_mean.shape[0], "Mismatch in number of samples"
        assert inputs.shape[0] == output_std.shape[0], "Mismatch in number of samples"
        
        output_mean = torch.from_numpy(output_mean).float()
        output_std = torch.from_numpy(output_std).float()
        inputs = torch.from_numpy(inputs).float()
        outputs = torch.stack((output_mean, output_std), dim=1)  # shape: (N, 2, T, output_dim)
        
        full_dataset = TensorDataset(inputs, outputs)

        total_len = len(full_dataset)
        val_len = int(0.1 * total_len)
        train_len = total_len - val_len
        self.train_dataset, self.val_dataset = random_split(full_dataset, [train_len, val_len])

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers
        )

    def test_dataloader(self):
        return self.val_dataloader()