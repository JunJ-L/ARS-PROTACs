"""ARS-PROTACs model with top-level cooperativity parameters."""

import torch
import torch.nn as nn

from model_components import (
    ESMWrapper,
    GraphTransformer,
    E3MoKA,
    DrugConditionedTargetFocus,
    AsymmetricGatedFusion,
    PhysChemEncoder,
)


class RolePairwiseInteraction(nn.Module):
    """Pairwise interaction block whose cooperativity gains are supplied by Model."""
    def __init__(self, dim=128):
        super().__init__()
        self.attention_layer = nn.Linear(dim, dim)
        self.target_attention_layer = nn.Linear(dim, dim)
        self.ligase_attention_layer = nn.Linear(dim, dim)
        self.relu = nn.LeakyReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, target_stream, e3_stream, gain_t, gain_l):
        target_proj = self.target_attention_layer(target_stream)  # [B, N_t+N_1+N_2, dim]
        e3_proj = self.ligase_attention_layer(e3_stream)  # [B, N_l+N_0+N_2, dim]

        combined_proj = target_proj.unsqueeze(2) + e3_proj.unsqueeze(1)  # [B, N_t+N_1+N_2, N_l+N_0+N_2, dim]
        pairwise_attn = self.attention_layer(self.relu(combined_proj))

        target_attn_weights = self.sigmoid(pairwise_attn.mean(2))  # [B, N_t+N_1+N_2, dim]
        e3_attn_weights = self.sigmoid(pairwise_attn.mean(1))  # [B, N_l+N_0+N_2, dim]

        target_stream = target_stream * (0.5 + gain_t * target_attn_weights)
        e3_stream = e3_stream * (0.5 + gain_l * e3_attn_weights)

        pooled_target_3d = torch.sum(target_stream, 1)  # [B, dim]
        pooled_e3_3d = torch.sum(e3_stream, 1)  # [B, dim]

        return pooled_target_3d, pooled_e3_3d, e3_attn_weights


class Model(nn.Module):
    """ARS-PROTACs architecture with top-level alpha registration."""
    def __init__(self,
                 e3_ligand_model,
                 ligase_esm_wrapper,
                 warhead_model,
                 target_esm_wrapper,
                 linker_model,
                 dim=320,
                 proj_dim=128,
                 protein_vocab_size=26,
                 desc_dim=64,
                 fp_dim=128,
                 drop_out=0.2,
                 gain_scale=0.1):
        super().__init__()

        self.ligase_ligand_model = e3_ligand_model      # E3-ligand 3D encoder
        self.ligase_model = ligase_esm_wrapper          # Parameter-free ESMWrapper(Identity)
        self.target_ligand_model = warhead_model        # Warhead 3D encoder
        self.target_model = target_esm_wrapper          # Parameter-free ESMWrapper(Identity)
        self.linker_model = linker_model                # Linker 3D encoder

        self.proj = nn.Linear(dim, proj_dim)  # ESM 320 → 128

        self.e3_moka = E3MoKA(
            protein_vocab_size, proj_dim, proj_dim, kernel_size=3, drop_out=drop_out
        )

        self.target_focus = DrugConditionedTargetFocus(dim=proj_dim)

        self.rpi = RolePairwiseInteraction(dim=proj_dim)

        # Top-level registration preserves the intended optimizer parameter order.
        self.gain_scale = gain_scale
        self.alpha_t = nn.Parameter(torch.zeros(1))
        self.alpha_l = nn.Parameter(torch.zeros(1))

        self.agf = AsymmetricGatedFusion(dim=proj_dim)

        self.physchem = PhysChemEncoder(
            fp_dim=fp_dim,
            num_physchem=6,
            num_components=3,
            desc_dim=desc_dim,
            drop_out=drop_out
        )

        classifier_input_dim = proj_dim * 2 + desc_dim  # 128*2 + 64 = 320
        self.relu = nn.LeakyReLU()

        self.dropout2 = nn.Dropout(drop_out)
        self.dropout3 = nn.Dropout(drop_out)

        self.fc1 = nn.Linear(classifier_input_dim, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        self.out = nn.Linear(128, 2)

    def forward(self,
                target_embed,
                target_tokens,
                warhead_graph,
                linker_graph,
                e3_ligand_graph,
                ligase_embed,
                ligase_tokens,
                mol_descriptors):
        target_mask = target_tokens.ne(0).unsqueeze(-1)  # [B, N_t, 1]
        e3_ligase_mask = ligase_tokens.ne(0).unsqueeze(-1)  # [B, N_l, 1]

        v_target_esm = self.proj(target_embed) * target_mask  # [B, N_t, 128]
        v_e3_esm = self.proj(ligase_embed) * e3_ligase_mask  # [B, N_l, 128]

        v_e3_ligand = self.ligase_ligand_model(e3_ligand_graph)   # E3 ligand [B, N_0, 128]
        v_warhead = self.target_ligand_model(warhead_graph)    # Warhead [B, N_1, 128]
        v_linker = self.linker_model(linker_graph)                   # Linker [B, N_2, 128]

        v_target_esm = self.target_focus(v_target_esm, v_warhead, mask=target_mask)  # [B, N_t, 128]

        e3_1d_feats = self.e3_moka(ligase_tokens, torch.cat([v_e3_ligand, v_linker], dim=1), mask=e3_ligase_mask)  # [B, N_l, 128]

        target_stream = torch.cat([v_target_esm, v_warhead, v_linker], dim=1)  # [B, N_t+N_1+N_2, 128]
        e3_stream = torch.cat([v_e3_esm, v_e3_ligand, v_linker], dim=1)  # [B, N_l+N_0+N_2, 128]

        gain_t = 1.0 + self.gain_scale * torch.tanh(self.alpha_t)
        gain_l = 1.0 + self.gain_scale * torch.tanh(self.alpha_l)

        pooled_target_3d, pooled_e3_3d, e3_attn_weights = self.rpi(
            target_stream, e3_stream, gain_t, gain_l
        )  # pooled_*: [B, 128]; e3_attn_weights: [B, N_l+N_0+N_2, 128]

        pooled_e3 = self.agf(pooled_e3_3d, e3_1d_feats, e3_attn_weights)  # [B, 128]

        desc_embed = self.physchem(mol_descriptors)  # [B, 64]

        deep_feats = torch.cat([pooled_target_3d, pooled_e3], dim=1)  # [B, 256]
        combined = torch.cat([deep_feats, desc_embed], dim=1)  # [B, 320]

        fully1 = self.relu(self.fc1(combined))  # [B, 512]
        fully1 = self.dropout2(fully1)  # [B, 512]
        fully2 = self.relu(self.fc2(fully1))  # [B, 256]
        fully2 = self.dropout3(fully2)  # [B, 256]
        fully3 = self.relu(self.fc3(fully2))  # [B, 128]

        predict = self.out(fully3)  # [B, 2]
        return predict
