import os
import numpy as np
import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.distributions import Normal, Independent
from torch.utils.data import Dataset, DataLoader
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from typing import Dict, List, Any

from acme import wrappers

from flygnn.flygnn import FlyGNN
from flybody.fly_envs import walk_imitation # type: ignore

# Recommended: enable Tensor Cores for FP32 matmul on A100
torch.set_float32_matmul_precision("high")
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("DISPLAY", "")

# ==================== Config ====================
MAX_UPDATES   = 50_000       # Total training steps (approx. MAX_UPDATES * N_STEPS)
GAMMA         = 0.99
GAE_LAMBDA    = 0.95
CLIP_RANGE    = 0.2
VF_COEF       = 0.5
ENT_COEF      = 0.01
LR            = 1e-4
MAX_GRAD_NORM = 1.0

FREEZE_POLICY_STEPS = 2048 * 50   # Number of optimizer steps to freeze policy (only train value net)
DET_ROLLOUT = False               # Whether to use deterministic actions during rollout; False = sample

UPDATES_PER_STEP = 2048

SAVE_TOP_K    = 3
SAVE_DIR      = "./logs/rl_ppo/checkpoints"
TB_DIR        = "./logs/rl_ppo"

# Paths should be replaced with actual checkpoint and config locations
POLICY_CKPT   = ".../checkpoints/epoch=XX-val_loss=YY.ckpt"  # <-- replace with actual path
POLICY_CFG    = ".../hparams.yaml"                           # <-- replace with actual path

os.makedirs(SAVE_DIR, exist_ok=True)

# ==================== Helper: flatten observation ====================
def flatten_obs(obs: Dict[str, Any], keys: List[str]) -> np.ndarray:
    parts = [np.asarray(obs[k]).ravel() for k in keys]
    out = np.concatenate(parts, axis=0)
    if out.dtype != np.float32:
        out = out.astype(np.float32, copy=False)
    return out

# ==================== Helper: value network ====================
class ValueNet(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)  # [B]

# ==================== Lightning Module: PPO ====================
class PPOAgent(pl.LightningModule):
    def __init__(self, env_maker, policy_cfg: str, policy_ckpt: str,
                 lr: float = LR, obs_keys = None):
        super().__init__()
        self.save_hyperparameters(ignore=['env_maker'])
        self.automatic_optimization = False

        # ---------- Single environment ----------
        self.env = env_maker()
        timestep = self.env.reset()
        self._obs_keys = obs_keys or list(timestep.observation.keys())
        obs0 = timestep.observation
        obs0 = flatten_obs(obs0, self._obs_keys)
        self.obs_dim = obs0.shape[0]
        
        self.act_dim = 59 # for walking task

        # ---------- Models ----------
        self.policy = FlyGNN.load_from_checkpoint(checkpoint_path = policy_ckpt, hparams_file = policy_cfg)
        self.policy.train()

        self.vf = ValueNet(self.obs_dim)

        # ---------- Stats ----------
        self.my_global_step = 0
        self.ep_return = 0.0
        self.ep_len = 0
        self.ema_return = None

        # Cache initial observation
        self._obs_np = obs0

    # Utility: np -> torch [1, obs_dim]
    def _to_tensor_obs(self, obs_np):
        return torch.from_numpy(obs_np).float().to(self.device).view(1, -1)

    def on_train_start(self):
        # Move models to device
        self.policy.to(self.device)
        self.vf.to(self.device)
        
        for p in self.policy.parameters():
            p.requires_grad = False
        
        self.policy.eval()
        self._policy_unfrozen = False

    def training_step(self, batch, batch_idx):
        opt_vf, opt_all = self.optimizers() # type:ignore
        if self.lr_schedulers():
            sched_all = self.lr_schedulers()[0]  # type:ignore
            
        opt_vf.zero_grad(set_to_none=True)
        opt_all.zero_grad(set_to_none=True)

        self.policy.reset()
        obs_np = self._obs_np  # cached observation from last rollout

        for _ in range(UPDATES_PER_STEP):
            self.my_global_step += 1
            
            # 1) s -> tensor
            s = self._to_tensor_obs(obs_np)  # [1, obs_dim]

            mu, std = self.policy.step(s)   # [1, act_dim], [1, act_dim]
            dist = Independent(Normal(mu, std), 1)

            # 2) Sample or deterministic
            a = dist.mean if DET_ROLLOUT else dist.sample()   # [1, act_dim]
            logp = dist.log_prob(a)                           # [1]

            # 3) Value
            v = self.vf(s)                                    # [1]

            # 4) Environment step
            act_np = a.detach().cpu().numpy().reshape(-1).astype(np.float32)
            ts = self.env.step(act_np)                        # Acme-like timestep
            obs_next_np = flatten_obs(ts.observation, self._obs_keys)
            r = float(ts.reward)
            done = bool(ts.last())
            
            with torch.no_grad():
                s_next = self._to_tensor_obs(obs_next_np)
                v_next = self.vf(s_next)

            # 5) TD(0)
            delta = r + GAMMA * (0.0 if done else 1.0) * v_next - v  # [1]

            # 6) Loss
            policy_loss = -(logp * delta.detach()).mean()
            value_loss  = 0.5 * delta.pow(2).mean()
            entropy     = dist.base_dist.entropy().sum(dim=-1).mean()
            loss = policy_loss + VF_COEF * value_loss - ENT_COEF * entropy

            # 7) Backward & update
            self.manual_backward(loss)

            # Freeze policy phase: only update value net
            freeze_policy = (self.my_global_step < FREEZE_POLICY_STEPS)
            if freeze_policy:
                nn.utils.clip_grad_norm_(self.vf.parameters(), MAX_GRAD_NORM)
            else:
                nn.utils.clip_grad_norm_(list(self.policy.parameters()) + list(self.vf.parameters()),
                                        MAX_GRAD_NORM)

            opt.step() # type:ignore
            opt.zero_grad(set_to_none=True) # type:ignore

            # 8) Stats & episode management
            self.ep_return += r
            self.ep_len += 1
            obs_np = obs_next_np
            if done:
                self.policy.reset()
                ts = self.env.reset()
                obs_np = flatten_obs(ts.observation, self._obs_keys)
                self._log_episode()

            # Logging
            self.log("loss/value", value_loss, on_step=True)
            if not freeze_policy:
                self.log("loss/policy", policy_loss, on_step=True)
                self.log("policy/entropy", entropy, on_step=True)
            else:
                self.log("phase", 0.0, on_step=True, prog_bar=True)  # 0 = value-only

        # Cache last obs
        self._obs_np = obs_np

        # LR logging
        if self.lr_schedulers():
            self.log("lr", self.lr_schedulers().get_last_lr()[0], on_step=True) # type:ignore
        return torch.tensor(0.0, device=self.device, requires_grad=True)

    def _log_episode(self):
        if self.ema_return is None:
            self.ema_return = self.ep_return
        else:
            self.ema_return = 0.95 * self.ema_return + 0.05 * self.ep_return

        self.log("episode/return", float(self.ep_return), on_step=True, prog_bar=True)
        self.log("episode/length", int(self.ep_len), on_step=True)
        self.log("episode/ema_return", float(self.ema_return), on_step=True, prog_bar=True)

        self.ep_return = 0.0
        self.ep_len = 0

    def configure_optimizers(self):
        opt_vf = torch.optim.AdamW(self.vf.parameters(), lr=LR, eps=1e-5)
        opt_all = torch.optim.AdamW(
            list(self.policy.parameters()) + list(self.vf.parameters()),
            lr=LR, eps=1e-5
        )
        sched_all = torch.optim.lr_scheduler.CosineAnnealingLR(opt_all, T_max=MAX_UPDATES)
        return [opt_vf, opt_all], [sched_all]


# ==================== Assembly ====================
def make_env():
    env = walk_imitation(
        # Replace with your dataset path
        ref_path="path/to/your/dataset.hdf5",  # <-- replace with actual dataset path
    )
    env = wrappers.SinglePrecisionWrapper(env)
    env = wrappers.CanonicalSpecWrapper(env, clip=True)
    return env

logger = TensorBoardLogger(TB_DIR, name="ppo_flygnn")
ckpt_cb = ModelCheckpoint(
    dirpath=SAVE_DIR,
    filename="step{step:08d}-ema{episode/ema_return:.2f}",
    monitor="episode/ema_return",
    mode="max",
    save_top_k=SAVE_TOP_K,
)
lr_cb = LearningRateMonitor(logging_interval="step")

trainer = pl.Trainer(
    accelerator="gpu",
    devices=1,
    strategy="auto",
    max_steps=MAX_UPDATES,  # use step count (better for on-policy)
    logger=logger,
    callbacks=[ckpt_cb, lr_cb],
    log_every_n_steps=10,
    enable_progress_bar=True,
)

if __name__ == "__main__":
    pl.seed_everything(42, workers=True)
    agent = PPOAgent(make_env, policy_cfg=POLICY_CFG, policy_ckpt=POLICY_CKPT, lr=LR)
    # Use a dummy DataLoader to trigger training loop; each batch = one rollout + update
    class _DummyDS(Dataset):
        def __len__(self): return 10**9
        def __getitem__(self, i): return i
    dl = DataLoader(_DummyDS(), batch_size=1, num_workers=0)
    trainer.fit(agent, dl)