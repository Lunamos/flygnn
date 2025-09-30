import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data, Dataset
from typing import Dict, List, Tuple, Optional
from enum import Enum
import os
import json

class Flow(Enum):
    """Enumeration of possible neuron flow types."""
    INTRINSIC = 0  # Internal connections
    AFFERENT = 1   # Sensory input
    EFFERENT = 2   # Motor output

class ConnectomeDataset():
    """
    This module handles the loading and processing of brain network data,
    including neurons and their connections.
    """

    def __init__(
        self,
        cached_dir: str,
        neurons_file: str,
        connections_file: str,
        idmapping_file: str = "",  # Currently unused: path is fixed to cached_dir/root_id_mapping.csv
    ):
        """
        Initialize the brain network dataset.
        """
        self.cached_dir = cached_dir
        self.neurons_file = neurons_file
        self.connections_file = connections_file
        self.idmapping_file = idmapping_file
        
        # Validate input files
        if not os.path.exists(neurons_file):
            raise FileNotFoundError(f"Neurons file not found: {neurons_file}")
        if not os.path.exists(connections_file):
            raise FileNotFoundError(f"Connections file not found: {connections_file}")
        
        # Process data if cached file does not exist
        if not os.path.exists(os.path.join(cached_dir, 'pyg_network_data.pt')):
            os.makedirs(cached_dir, exist_ok=True)
            self.process()
            
        # Load processed PyG data
        self.data = torch.load(os.path.join(cached_dir, 'pyg_network_data.pt'), weights_only=False)

    def process(self):
        """Process the raw data into the format required for the GNN."""
        print("Processing PyG Network Data for Connectome.")
        
        print(f"Loading neurons from {self.neurons_file}")
        neurons_df = pd.read_csv(self.neurons_file)
        print(f"Loading connections from {self.connections_file}")
        connections_df = pd.read_csv(self.connections_file)
        
        # Step 1: Process root_id_mapping
        print("Step 1: Process root_id_mapping")
        rootid_mapping_path = os.path.join(self.cached_dir, 'root_id_mapping.csv')
        if os.path.exists(rootid_mapping_path):
            print(f"Found cached root_id_mapping. Loading {rootid_mapping_path}")
            idmapping_df = pd.read_csv(rootid_mapping_path)
        else:
            print(f"No cached root_id_mapping found. Creating new one to {rootid_mapping_path}")
            root_ids = sorted(neurons_df['root_id'].unique())
            idmapping_df = pd.DataFrame({
                'root_id': root_ids,
                'index': range(len(root_ids))
            })
            idmapping_df.to_csv(rootid_mapping_path, index=False)
        print(f"Root ID mapping shape: {idmapping_df.shape}")
        print(f"Root ID mapping preview:\n {idmapping_df.head()}")
        self.root_id_to_idx = dict(zip(idmapping_df['root_id'], idmapping_df['index']))
        
        # Step 2: Process node features
        print("Step 2: Process node features")
        if os.path.exists(os.path.join(self.cached_dir, 'feature_encodings.pt')):
            print(f"Found cached feature encodings. Loading {os.path.join(self.cached_dir, 'feature_encodings.pt')}")
            node_features = torch.load(os.path.join(self.cached_dir, 'feature_encodings.pt'), weights_only=False)
        else:
            print(f"No cached feature encodings found. Processing new ones to {os.path.join(self.cached_dir, 'feature_encodings.pt')}")
            node_features = self._process_node_features(neurons_df)
            torch.save(node_features, os.path.join(self.cached_dir, 'node_features.pt'))
        print(f"Node features shape: {node_features.shape}")
        print(f"Node features preview:\n {node_features[:5]}")
        
        # Step 3: Process edge index and edge attributes
        print("Step 3: Process edge index and edge attributes")
        if os.path.exists(os.path.join(self.cached_dir, 'edge_index.pt')):
            print(f"Found cached edge index. Loading {os.path.join(self.cached_dir, 'edge_index.pt')}")
            edge_index = torch.load(os.path.join(self.cached_dir, 'edge_index.pt'), weights_only=False)
            edge_attr = torch.load(os.path.join(self.cached_dir, 'edge_attr.pt'), weights_only=False)
        else:
            print(f"No cached edge index found. Processing new ones to {os.path.join(self.cached_dir, 'edge_index.pt')}")
            edge_index, edge_attr = self._process_edges(connections_df)
            torch.save(edge_index, os.path.join(self.cached_dir, 'edge_index.pt'))
            torch.save(edge_attr, os.path.join(self.cached_dir, 'edge_attr.pt'))
        print(f"Edge index shape: {edge_index.shape}")
        print(f"Edge index preview:\n {edge_index[:5]}")
        print(f"Edge attributes shape: {edge_attr.shape}")
        print(f"Edge attributes preview:\n {edge_attr[:5]}")
        
        # Step 4: Create flow type masks
        print("Step 4: Create flow type masks")
        flow_path = os.path.join(self.cached_dir, 'flow_masks.pt')
        if os.path.exists(flow_path):
            print(f"Found cached flow masks. Loading {flow_path}")
            flow_masks = torch.load(flow_path, weights_only=False)
        else:
            print(f"No cached flow masks found. Creating new ones to {flow_path}")
            flow_masks = self._create_flow_masks(neurons_df)
            torch.save(flow_masks, flow_path)
        print(f"Flow masks shape: {flow_masks['afferent'].shape}")
        print(f"Flow masks preview:\n {flow_masks['afferent'][:5]}")
        
        # Step 5: Create PyG Data object
        print("Step 5: Create PyG Data object")
        data = Data(
            x=node_features,
            edge_index=edge_index,
            edge_attr=edge_attr,
            afferent_mask=flow_masks['afferent'],
            efferent_mask=flow_masks['efferent'],
            intrinsic_mask=flow_masks['intrinsic']
        )
        
        # Save cached data
        torch.save(data, os.path.join(self.cached_dir, 'pyg_network_data.pt'))
        print("Done!")

    def _process_node_features(self, neurons_df: pd.DataFrame) -> torch.Tensor:
        """
        Process node features from the neurons dataframe.
        """
        print("\nProcessing node features")
        # Map root_id to index and sort
        print("Mapping root_id to index and sorting")
        neurons_df['index'] = neurons_df['root_id'].map(self.root_id_to_idx)
        neurons_df = neurons_df.sort_values(by='index')
        print(f"Sorted neurons_df preview:\n{neurons_df[['root_id', 'index']].head()}")
        
        # Process categorical features
        print("Processing categorical features")
        categorical_columns = ['flow', 'super_class', 'class', 'sub_class', 'side', 'nerve']  
        print(f"Categorical columns: {categorical_columns}")
        
        encoded_features = []
        for col in categorical_columns:
            print(f"Processing column: {col}")
            encoded = pd.get_dummies(neurons_df[col], prefix=col)
            print(f"Created {encoded.shape[1]} features for {col}")
            encoded_features.append(encoded)
        
        # Process numerical features
        print("\nProcessing numerical features")
        numerical_columns = ['length_nm', 'area_nm', 'size_nm']
        print(f"Numerical columns: {numerical_columns}")
        numerical_features = neurons_df[numerical_columns].to_numpy(dtype=np.float32)
        
        # Handle missing values
        print("Handling NaN values in numerical features")
        numerical_features = np.nan_to_num(numerical_features, nan=0.0)
        
        # Normalize numerical features
        print("Normalizing numerical features")
        mean = np.mean(numerical_features, axis=0)
        std = np.std(numerical_features, axis=0) + 1e-8
        numerical_features = (numerical_features - mean) / std
        
        # Combine all features
        print("\nCombining all features")
        all_features = np.concatenate([numerical_features] + [feat.values for feat in encoded_features], axis=1)
        print(f"Final feature shape: {all_features.shape}")
        print(f"Feature preview (first 2 rows):\n{all_features[:2]}")
        
        return torch.FloatTensor(all_features)

    def _process_edges(self, df: pd.DataFrame) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Process edge information from the connections dataframe.
        """
        print("\nProcessing edges")
        # Map root_ids to indices
        pre_indices = df['pre_root_id'].map(self.root_id_to_idx)
        post_indices = df['post_root_id'].map(self.root_id_to_idx)
        
        # Filter out invalid connections
        valid_connections = ~(pre_indices.isna() | post_indices.isna())
        if not valid_connections.all():
            print(f"Filtered out {(~valid_connections).sum()} connections with missing neurons")
            df = df[valid_connections]
            pre_indices = pre_indices[valid_connections]
            post_indices = post_indices[valid_connections]
        else:
            print("No connections with missing neurons")
        
        pre_indices = pre_indices.astype(np.int64)
        post_indices = post_indices.astype(np.int64)
        
        # Create edge index tensor
        edge_index = torch.stack([
            torch.tensor(pre_indices.values, dtype=torch.long),
            torch.tensor(post_indices.values, dtype=torch.long)
        ])
        print(f"Edge index shape: {edge_index.shape}")
        print(f"Edge index value range: [{edge_index.min()}, {edge_index.max()}]")
        
        # Create edge attributes
        print("\nProcessing edge attributes")
        nt_one_hot = pd.get_dummies(df['nt_type'])
        print(f"NT types: {list(nt_one_hot.columns)}")
        print(f"NT one-hot encoding shape: {nt_one_hot.shape}")
        nt_indices = torch.tensor(nt_one_hot.values, dtype=torch.float)
        
        # Normalize synapse counts
        print("\nProcessing synapse counts")
        syn_counts = torch.tensor(df['syn_count'].values, dtype=torch.float)
        mean = syn_counts.mean()
        std = syn_counts.std()
        print(f"Synapse count stats - mean: {mean:.2f}, std: {std:.2f}")
        syn_counts = (syn_counts - mean) / (std + 1e-4)
        
        # Combine edge attributes
        edge_attr = torch.cat([syn_counts.unsqueeze(1), nt_indices], dim=1)
        print(f"\nFinal edge attributes shape: {edge_attr.shape}")
        print(f"Edge attributes preview (first 2 rows):\n{edge_attr[:2]}")
        
        return edge_index, edge_attr

    def _create_flow_masks(self, df: pd.DataFrame) -> Dict[str, torch.Tensor]:
        """
        Create boolean masks for each flow type.
        """
        flow_types = {
            'intrinsic': 'intrinsic',
            'afferent': 'afferent',
            'efferent': 'efferent'
        }
        
        masks = {}
        for name, flow_type in flow_types.items():
            mask = (df['flow'].str.lower() == flow_type)
            masks[name] = torch.tensor(mask.values, dtype=torch.bool)
        
        return masks 
