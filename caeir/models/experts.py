"""CNN, Transformer and directional state-space experts."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from einops import repeat
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref
from timm.models.vision_transformer import Block as TransformerBlock


class SS1D(nn.Module):
    def __init__(
        self,
        d_model,
        d_state=16,
        d_conv=3,
        expand=2,
        dt_rank="auto",
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
        dropout=0.0,
        conv_bias=True,
        bias=False,
        device=None,
        dtype=None,
        low_dim=16,
        **kwargs,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = low_dim
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=(d_conv - 1) // 2,
            **factory_kwargs,
        )
        self.act = nn.SiLU()

        self.x_proj = nn.Linear(
            self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs
        )
        self.dt_proj = self.dt_init(
            self.dt_rank,
            self.d_inner,
            dt_scale,
            dt_init,
            dt_min,
            dt_max,
            dt_init_floor,
            **factory_kwargs,
        )

        self.A_logs = self.A_log_init(self.d_state, self.d_inner)
        self.Ds = self.D_init(self.d_inner)

        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else None

    @staticmethod
    def dt_init(
        dt_rank,
        d_inner,
        dt_scale=1.0,
        dt_init="random",
        dt_min=0.001,
        dt_max=0.1,
        dt_init_floor=1e-4,
        **factory_kwargs,
    ):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)
        dt_init_std = dt_rank**-0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError
        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        dt_proj.bias._no_reinit = True
        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, device=None):
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device), "n -> d n", d=d_inner
        ).contiguous()
        A_log = nn.Parameter(torch.log(A))
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, device=None):
        D = nn.Parameter(torch.ones(d_inner, device=device))
        D._no_weight_decay = True
        return D

    def forward_core(self, x: torch.Tensor):
        orig_dtype = x.dtype
        x_seq = x
        x_dbl = torch.einsum("b d l, c d -> b c l", x_seq, self.x_proj.weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=1)
        dts = torch.einsum("b r l, d r -> b d l", dts, self.dt_proj.weight)

        xs, dts = x_seq.float(), dts.contiguous().float()
        Bs, Cs = Bs.float(), Cs.float()
        Ds = self.Ds.float().view(-1)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        dt_proj_bias = self.dt_proj.bias.float().view(-1)

        scan = selective_scan_fn if xs.is_cuda else selective_scan_ref
        out_y = scan(
            xs,
            dts,
            As,
            Bs,
            Cs,
            Ds,
            z=None,
            delta_bias=dt_proj_bias,
            delta_softplus=True,
            return_last_state=False,
        )
        return out_y.to(orig_dtype)

    def forward(self, x: torch.Tensor, **kwargs):
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)
        x = x.permute(0, 2, 1).contiguous()
        x = self.act(self.conv1d(x))
        y = self.forward_core(x).permute(0, 2, 1).contiguous()
        y = self.out_norm(y) * F.silu(z)
        out = self.out_proj(y)
        if self.dropout is not None:
            out = self.dropout(out)
        return out


class ScanExpert(nn.Module):
    def __init__(self, mamba_module: nn.Module, scan_type: str = "horizontal"):
        super().__init__()
        self.mamba = mamba_module
        self.scan_type = scan_type

    def _get_scan_indices(self, L: int, device: torch.device):
        H = W = int(math.sqrt(L))
        if self.scan_type == "horizontal":
            return torch.arange(L, device=device)
        elif self.scan_type == "vertical":
            idx = torch.arange(L, device=device).view(H, W)
            return idx.transpose(0, 1).flatten()
        else:
            raise ValueError(f"Unknown scan type: {self.scan_type}")

    def forward(self, x: torch.Tensor):
        B, L, C = x.shape
        scan_idx = self._get_scan_indices(L, x.device)
        x_scanned = x[:, scan_idx, :]
        out_scanned = self.mamba(x_scanned)
        unscan_idx = torch.argsort(scan_idx)
        out_restored = out_scanned[:, unscan_idx, :]
        return out_restored


class CNNExpertWrapper(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=1, groups=d_model, bias=False),
            nn.BatchNorm2d(d_model),
            nn.SiLU(),
            nn.Conv2d(d_model, d_model, kernel_size=1, bias=False),
            nn.BatchNorm2d(d_model),
        )

    def forward(self, x: torch.Tensor):
        B, L, C = x.shape
        H = W = int(math.sqrt(L))
        x_grid = x.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()
        out_grid = self.conv(x_grid)
        out_seq = out_grid.permute(0, 2, 3, 1).view(B, L, C).contiguous()
        return out_seq


class TransformerExpertWrapper(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.block = TransformerBlock(
            dim=d_model, num_heads=8, mlp_ratio=4.0, qkv_bias=True, norm_layer=nn.LayerNorm
        )

    def forward(self, x: torch.Tensor):
        return self.block(x)
