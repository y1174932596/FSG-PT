"""Verbatim DoP core architectures preserved from hikvision-research/DoP.

Source commit: eb3626a (https://github.com/hikvision-research/DoP).
Paper: Decoder-only Pre-training Enhancement for Spatio-temporal Traffic Forecasting (CIKM 2025).
Layer names, tensor shapes, parameter initialization, Welch PSD normalization,
and Laplacian PE calculation are preserved 1:1 for lossless numerical parity.
"""

import math
from typing import Optional

import numpy as np
import scipy.sparse as sp
from scipy.signal import welch
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from positional_encodings.torch_encodings import PositionalEncoding1D


class PatchEmbedding(nn.Module):
    """Patchify time series via non-overlapping strided 2D convolution."""

    def __init__(self, patch_size: int, in_channel: int, embed_dim: int, norm_layer=None):
        super().__init__()
        self.output_channel = embed_dim
        self.len_patch = patch_size
        self.input_channel = in_channel
        self.input_embedding = nn.Conv2d(
            in_channel,
            embed_dim,
            kernel_size=(self.len_patch, 1),
            stride=(self.len_patch, 1),
        )
        self.norm_layer = norm_layer if norm_layer is not None else nn.Identity()

    def forward(self, long_term_history: torch.Tensor) -> torch.Tensor:
        batch_size, num_nodes, num_feat, len_time_series = long_term_history.shape
        long_term_history = long_term_history.unsqueeze(-1)  # [B, N, C, L, 1]
        long_term_history = long_term_history.reshape(
            batch_size * num_nodes, num_feat, len_time_series, 1
        )
        output = self.input_embedding(long_term_history)
        output = self.norm_layer(output)
        output = output.squeeze(-1).view(batch_size, num_nodes, self.output_channel, -1)
        assert output.shape[-1] == len_time_series / self.len_patch
        return output


class PositionalEncoding(nn.Module):
    """Dual-view temporal embedding (sinusoidal, tod, dow, Welch PSD) + spatial Laplacian PE."""

    def __init__(self, embed_dim: int, adj_mx: np.ndarray, steps_per_day: int = 288):
        super().__init__()
        self.embed_dim = embed_dim
        weekday_size = 7
        frequency_band_num = 4
        self.steps_per_day = steps_per_day
        minute_size = self.steps_per_day
        self.dow_pe = nn.Embedding(weekday_size, embed_dim)
        self.tod_pe = nn.Embedding(minute_size, embed_dim)
        self.psd_pe = nn.Embedding(frequency_band_num, embed_dim)
        self.lape_dim = 8
        self.lape_to_pe = nn.Linear(self.lape_dim, self.embed_dim)
        self.lape_vec = self._cal_lape(adj_mx)

    def get_temporal_pe(self, input_data: torch.Tensor) -> torch.Tensor:
        batch_size, num_nodes, num_patches, num_feat = input_data.shape
        pe1d = PositionalEncoding1D(num_feat).to(input_data.device)
        tp_pe = pe1d(input_data.view(batch_size * num_nodes, num_patches, num_feat))
        return tp_pe.view(batch_size, num_nodes, num_patches, num_feat)

    def get_dow_pe(self, input_data: torch.Tensor) -> torch.Tensor:
        batch_size, num_nodes, _, num_points = input_data.shape
        num_patches = num_points // 12
        time_point = input_data[:, :, :, ::12].flatten().long()
        return self.dow_pe(time_point).view(batch_size, num_nodes, num_patches, -1)

    def get_tod_pe(self, input_data: torch.Tensor) -> torch.Tensor:
        batch_size, num_nodes, _, num_points = input_data.shape
        num_patches = num_points // 12
        time_point = input_data[:, :, :, ::12].flatten()
        time_point = (time_point * self.steps_per_day).round().long()
        return self.tod_pe(time_point).view(batch_size, num_nodes, num_patches, -1)

    def get_psd_pe(self, input_data: torch.Tensor) -> torch.Tensor:
        fs = 1 / 300
        batch_size, num_nodes, _, num_points = input_data.shape
        num_patches = num_points // 12
        patch_data = input_data.squeeze(-2).view(batch_size, num_nodes, num_patches, -1).cpu()
        _, pxx = welch(patch_data, fs, nperseg=6)
        pxx_sum = torch.tensor(pxx).sum(dim=-1, keepdim=True)
        pxx = pxx / pxx_sum
        pxx = torch.nan_to_num(pxx, nan=0.0)
        psd_emb = self.psd_pe(torch.LongTensor([0, 1, 2, 3]).to(input_data.device))
        return torch.matmul(pxx.to(input_data.device), psd_emb)

    def get_spectral_pe(self) -> torch.Tensor:
        return self.lape_to_pe(self.lape_vec.to(self.lape_to_pe.weight.device))

    def _cal_lape(self, adj_mx: np.ndarray) -> torch.Tensor:
        lap, isolated_point_num = self._calculate_normalized_laplacian(adj_mx)
        eig_val, eig_vec = np.linalg.eig(lap.toarray())
        idx = eig_val.argsort()
        eig_val, eig_vec = eig_val[idx], np.real(eig_vec[:, idx])
        laplacian_pe = torch.from_numpy(
            eig_vec[:, isolated_point_num + 1 : self.lape_dim + isolated_point_num + 1]
        ).float()
        laplacian_pe.requires_grad = False
        return laplacian_pe

    @staticmethod
    def _calculate_normalized_laplacian(adj: np.ndarray):
        adj = sp.coo_matrix(adj)
        deg = np.array(adj.sum(1))
        isolated_point_num = np.sum(np.where(deg, 0, 1))
        d_inv_sqrt = np.power(deg, -0.5).flatten()
        d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0
        d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
        normalized_laplacian = (
            sp.eye(adj.shape[0])
            - adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt).tocoo()
        )
        return normalized_laplacian, isolated_point_num


class TransformerDecoderLayers(nn.Module):
    """Causal self-attention stack implemented with TransformerEncoder + upper-tri -inf mask."""

    def __init__(
        self,
        hidden_dim: int,
        nlayers: int,
        mlp_ratio: int,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = hidden_dim
        decoder_layers = TransformerEncoderLayer(
            hidden_dim, num_heads, hidden_dim * mlp_ratio, dropout
        )
        self.transformer_decoder = TransformerEncoder(decoder_layers, nlayers)

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        batch_size, num_nodes, num_patches, dim = src.shape
        src = src * math.sqrt(self.d_model)
        src = src.contiguous()
        src = src.view(batch_size * num_nodes, num_patches, dim)
        src = src.transpose(0, 1)
        mask_matrix = torch.triu(
            torch.ones(num_patches, num_patches) * torch.tensor(float("-inf")),
            diagonal=1,
        ).to(src.device)
        output = self.transformer_decoder(src, mask=mask_matrix)
        output = output.transpose(0, 1).view(batch_size, num_nodes, num_patches, dim)
        return output


class DoPPretrainCore(nn.Module):
    """Verbatim DoPPretrain module from hikvision-research/DoP."""

    def __init__(
        self,
        patch_size: int,
        in_channel: int,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: int,
        dropout: float,
        temporal_decoder_1_depth: int,
        temporal_decoder_2_depth: int,
        adj_mx: np.ndarray,
        used_length: int = 288 * 7,
        mode: str = "pre-train",
    ):
        super().__init__()
        assert mode in ["pre-train", "forecasting"], "Error mode."
        self.patch_size = patch_size
        self.in_channel = in_channel
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.mode = mode
        self.mlp_ratio = mlp_ratio
        self.selected_feature = 0

        self.patch_embedding = PatchEmbedding(
            patch_size, in_channel, embed_dim, norm_layer=None
        )
        self.positional_encoding = PositionalEncoding(embed_dim, adj_mx)
        self.adj_mx = adj_mx
        self.temporal_decoder_1 = TransformerDecoderLayers(
            embed_dim, temporal_decoder_1_depth, mlp_ratio, num_heads, dropout
        )
        self.temporal_decoder_1_norm = nn.LayerNorm(embed_dim)
        self.temporal_decoder_2 = TransformerDecoderLayers(
            embed_dim, temporal_decoder_2_depth, mlp_ratio, num_heads, dropout
        )
        self.temporal_decoder_2_norm = nn.LayerNorm(embed_dim)
        self.predictor = nn.Linear(embed_dim, patch_size)
        self.used_length = used_length

    def dop_model(self, long_term_history: torch.Tensor, pre_train: bool) -> torch.Tensor:
        long_term_ts = long_term_history[:, :, [0], :]
        long_term_tod = long_term_history[:, :, [1], :]
        long_term_dow = long_term_history[:, :, [2], :]

        patches = self.patch_embedding(long_term_ts)
        patches = patches.transpose(-1, -2)

        tp_pe = self.positional_encoding.get_temporal_pe(patches)
        tod_pe = self.positional_encoding.get_tod_pe(long_term_tod)
        dow_pe = self.positional_encoding.get_dow_pe(long_term_dow)
        psd_pe = self.positional_encoding.get_psd_pe(long_term_history[:, :, [0], :])
        temporal_emb = tp_pe + tod_pe + dow_pe + psd_pe

        patches = patches + temporal_emb
        patches = self.temporal_decoder_1(patches)
        patches = self.temporal_decoder_1_norm(patches)

        spectral_pe = self.positional_encoding.get_spectral_pe()
        spatial_emb = spectral_pe.unsqueeze(0).unsqueeze(2)
        patches = patches + spatial_emb

        patches = self.temporal_decoder_2(patches)
        patches = self.temporal_decoder_2_norm(patches)

        if pre_train:
            return self.predictor(patches)
        return patches

    def forward(
        self,
        history_data: torch.Tensor,
        future_data: Optional[torch.Tensor] = None,
        batch_seen: Optional[int] = None,
        epoch: Optional[int] = None,
        **kwargs,
    ):
        history_data = history_data.permute(0, 2, 3, 1)  # [B, N, 3, T_long]

        if self.used_length != 288 * 7:
            history_len = self.used_length
            time_point_num = history_data.shape[-1]
            history_data = history_data[:, :, :, time_point_num - history_len :]

        if self.mode == "pre-train":
            prediction = self.dop_model(history_data, True)
            label_full = (
                history_data.permute(0, 3, 1, 2)
                .unfold(1, self.patch_size, self.patch_size)[
                    :, 1:, :, self.selected_feature, :
                ]
                .transpose(1, 2)
            )
            batch_size, num_nodes, _, _ = label_full.shape
            return (
                prediction[:, :, :-1, :].view(batch_size, num_nodes, -1).transpose(1, 2),
                label_full.view(batch_size, num_nodes, -1).transpose(1, 2),
            )
        return self.dop_model(history_data, False)


class nconv(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        adj = adj.to(x.device)
        if len(adj.shape) == 3:
            x = torch.einsum("ncvl,nvw->ncwl", (x, adj))
        else:
            x = torch.einsum("ncvl,vw->ncwl", (x, adj))
        return x.contiguous()


class linear(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.mlp = nn.Conv2d(
            c_in, c_out, kernel_size=(1, 1), padding=(0, 0), stride=(1, 1), bias=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class gcn(nn.Module):
    def __init__(self, c_in: int, c_out: int, dropout: float, support_len: int = 3, order: int = 2):
        super().__init__()
        self.nconv = nconv()
        c_in = (order * support_len + 1) * c_in
        self.mlp = linear(c_in, c_out)
        self.dropout = dropout
        self.order = order

    def forward(self, x: torch.Tensor, support) -> torch.Tensor:
        out = [x]
        for a in support:
            x1 = self.nconv(x, a)
            out.append(x1)
            for _ in range(2, self.order + 1):
                x2 = self.nconv(x1, a)
                out.append(x2)
                x1 = x2
        h = torch.cat(out, dim=1)
        h = self.mlp(h)
        h = F.dropout(h, self.dropout, training=self.training)
        return h


class GraphWaveNet(nn.Module):
    """Verbatim DoP-enhanced GraphWaveNet backend from hikvision-research/DoP."""

    def __init__(
        self,
        num_nodes: int,
        supports,
        dropout: float = 0.3,
        gcn_bool: bool = True,
        addaptadj: bool = True,
        aptinit=None,
        in_dim: int = 2,
        out_dim: int = 12,
        residual_channels: int = 32,
        dilation_channels: int = 32,
        skip_channels: int = 256,
        end_channels: int = 512,
        kernel_size: int = 2,
        blocks: int = 4,
        layers: int = 2,
        **kwargs,
    ):
        super().__init__()
        self.dropout = dropout
        self.blocks = blocks
        self.layers = layers
        self.gcn_bool = gcn_bool
        self.addaptadj = addaptadj

        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.bn = nn.ModuleList()
        self.gconv = nn.ModuleList()
        self.fc_his = nn.Sequential(
            nn.Linear(96, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU()
        )
        self.fc_periodic = nn.Sequential(
            nn.Linear(12, 96), nn.ReLU(), nn.Linear(96, 256)
        )
        self.start_conv = nn.Conv2d(
            in_channels=in_dim, out_channels=residual_channels, kernel_size=(1, 1)
        )
        self.supports = supports

        receptive_field = 1
        self.supports_len = 0
        if supports is not None:
            self.supports_len += len(supports)

        if gcn_bool and addaptadj:
            if aptinit is None:
                if supports is None:
                    self.supports = []
                self.nodevec1 = nn.Parameter(torch.randn(num_nodes, 10), requires_grad=True)
                self.nodevec2 = nn.Parameter(torch.randn(10, num_nodes), requires_grad=True)
                self.supports_len += 1
            else:
                if supports is None:
                    self.supports = []
                m, p, n = torch.svd(aptinit)
                initemb1 = torch.mm(m[:, :10], torch.diag(p[:10] ** 0.5))
                initemb2 = torch.mm(torch.diag(p[:10] ** 0.5), n[:, :10].t())
                self.nodevec1 = nn.Parameter(initemb1, requires_grad=True)
                self.nodevec2 = nn.Parameter(initemb2, requires_grad=True)
                self.supports_len += 1

        for _ in range(blocks):
            additional_scope = kernel_size - 1
            new_dilation = 1
            for _ in range(layers):
                self.filter_convs.append(
                    nn.Conv2d(
                        in_channels=residual_channels,
                        out_channels=dilation_channels,
                        kernel_size=(1, kernel_size),
                        dilation=new_dilation,
                    )
                )
                self.gate_convs.append(
                    nn.Conv2d(
                        in_channels=residual_channels,
                        out_channels=dilation_channels,
                        kernel_size=(1, kernel_size),
                        dilation=new_dilation,
                    )
                )
                self.residual_convs.append(
                    nn.Conv2d(
                        in_channels=dilation_channels,
                        out_channels=residual_channels,
                        kernel_size=(1, 1),
                    )
                )
                self.skip_convs.append(
                    nn.Conv2d(
                        in_channels=dilation_channels,
                        out_channels=skip_channels,
                        kernel_size=(1, 1),
                    )
                )
                self.bn.append(nn.BatchNorm2d(residual_channels))
                new_dilation *= 2
                receptive_field += additional_scope
                additional_scope *= 2
                if self.gcn_bool:
                    self.gconv.append(
                        gcn(
                            dilation_channels,
                            residual_channels,
                            dropout,
                            support_len=self.supports_len,
                        )
                    )

        self.end_conv_1 = nn.Conv2d(
            in_channels=skip_channels,
            out_channels=end_channels,
            kernel_size=(1, 1),
            bias=True,
        )
        self.end_conv_2 = nn.Conv2d(
            in_channels=end_channels,
            out_channels=out_dim,
            kernel_size=(1, 1),
            bias=True,
        )
        self.receptive_field = receptive_field

    def forward(
        self,
        input: torch.Tensor,
        hidden_states=None,
        periodic=None,
        his_gate: Optional[torch.Tensor] = None,
        per_gate: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        input = input.transpose(1, 3)  # [B, C, N, L]
        input = F.pad(input, (1, 0, 0, 0))
        input = input[:, :2, :, :]
        in_len = input.size(3)
        if in_len < self.receptive_field:
            x = F.pad(input, (self.receptive_field - in_len, 0, 0, 0))
        else:
            x = input
        x = self.start_conv(x)
        skip = 0

        new_supports = None
        if self.gcn_bool and self.addaptadj and self.supports is not None:
            adp = F.softmax(F.relu(torch.mm(self.nodevec1, self.nodevec2)), dim=1)
            new_supports = self.supports + [adp]

        for i in range(self.blocks * self.layers):
            residual = x
            flt = torch.tanh(self.filter_convs[i](residual))
            gate = torch.sigmoid(self.gate_convs[i](residual))
            x = flt * gate

            s = self.skip_convs[i](x)
            try:
                skip = skip[:, :, :, -s.size(3) :]
            except Exception:
                skip = 0
            skip = s + skip

            if self.gcn_bool and self.supports is not None:
                if self.addaptadj:
                    x = self.gconv[i](x, new_supports)
                else:
                    x = self.gconv[i](x, self.supports)
            else:
                x = self.residual_convs[i](x)

            x = x + residual[:, :, :, -x.size(3) :]
            x = self.bn[i](x)

        hidden_states_st = self.fc_his(hidden_states)
        hidden_states_st = hidden_states_st.transpose(1, 2).unsqueeze(-1)
        if his_gate is not None:
            hidden_states_st = hidden_states_st * his_gate.to(dtype=hidden_states_st.dtype)
        skip = skip + hidden_states_st

        fc_periodic_emb = (
            self.fc_periodic(periodic[:, :, :, 0].squeeze(-1).transpose(1, 2))
            .unsqueeze(-1)
            .transpose(1, 2)
        )
        if per_gate is not None:
            fc_periodic_emb = fc_periodic_emb * per_gate.to(dtype=fc_periodic_emb.dtype)
        skip = skip + fc_periodic_emb

        x = F.relu(skip)
        x = F.relu(self.end_conv_1(x))
        x = self.end_conv_2(x)
        x = x.squeeze(-1).transpose(1, 2)  # [B, N, P]
        return x


def _strip_pretrain_state_dict_prefixes(state_dict: dict) -> dict:
    """Normalize checkpoints from both BasicTS v1 (core.*) and upstream DoP."""
    cleaned = {}
    for key, val in state_dict.items():
        new_key = key
        for prefix in ("module.core.", "module.", "core."):
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix) :]
                break
        cleaned[new_key] = val
    return cleaned


class DoPForecastCore(nn.Module):
    """Verbatim DoPForecast module with compatible v1/upstream checkpoint loader."""

    def __init__(
        self,
        dataset_name: str,
        pre_trained_path: Optional[str],
        pretrain_args: dict,
        backend_args: dict,
        freeze_pretrain_eval: bool = False,
    ):
        super().__init__()
        self.dataset_name = dataset_name
        self.pre_trained_path = pre_trained_path or ""
        self.freeze_pretrain_eval = freeze_pretrain_eval
        self.pre_trained_model = DoPPretrainCore(**pretrain_args)
        self.backend = GraphWaveNet(**backend_args)

        if self.pre_trained_path:
            self.load_pre_trained_model()
        else:
            for param in self.pre_trained_model.parameters():
                param.requires_grad = False

    def load_pre_trained_model(self) -> None:
        checkpoint_dict = torch.load(self.pre_trained_path, map_location="cpu")
        state_dict = checkpoint_dict.get("model_state_dict", checkpoint_dict)
        state_dict = _strip_pretrain_state_dict_prefixes(state_dict)
        self.pre_trained_model.load_state_dict(state_dict, strict=True)
        for param in self.pre_trained_model.parameters():
            param.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_pretrain_eval:
            self.pre_trained_model.eval()
        return self

    def forward(
        self,
        history_data: torch.Tensor,
        long_history_data: torch.Tensor,
        future_data: Optional[torch.Tensor] = None,
        batch_seen: Optional[int] = None,
        epoch: Optional[int] = None,
        **kwargs,
    ) -> torch.Tensor:
        short_term_history = history_data
        pretrain_frozen = not any(p.requires_grad for p in self.pre_trained_model.parameters())
        if pretrain_frozen and not long_history_data.requires_grad:
            with torch.no_grad():
                hidden_states_st = self.pre_trained_model(long_history_data)
        else:
            hidden_states_st = self.pre_trained_model(long_history_data)
        out_len = 1
        hidden_states = hidden_states_st[:, :, -out_len, :]
        y_hat = (
            self.backend(
                short_term_history,
                hidden_states=hidden_states,
                periodic=long_history_data[:, :12, :, :],
            )
            .transpose(1, 2)
            .unsqueeze(-1)
        )
        return y_hat
