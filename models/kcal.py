"""Knowledge-Guided Cross-Modal Adaptive Learning (KCAL)."""

import torch
from einops import repeat
from torch import nn

from .bert import BertTextEncoder
from .hk_tsa import HKTSA
from .km_biaml import KMBiAML
from .layers import CrossTransformer, Transformer


class KCAL(nn.Module):
    """Complete paper model: HK-TSA, KM-BiAML and sentiment regression."""

    def __init__(self, args):
        super().__init__()
        self.cfg = args.model
        cfg = self.cfg
        self.h_hyper = nn.Parameter(torch.ones(1, cfg.token_len, cfg.token_dim))
        self.bertmodel = BertTextEncoder(
            use_finetune=True, transformers="bert", pretrained=cfg.bert_pretrained
        )
        self.proj_l = nn.Sequential(
            nn.Linear(cfg.l_input_dim, cfg.l_proj_dst_dim),
            Transformer(
                num_frames=cfg.l_input_length, save_hidden=False,
                token_len=cfg.token_length, dim=cfg.proj_input_dim,
                depth=cfg.proj_depth, heads=cfg.proj_heads, mlp_dim=cfg.proj_mlp_dim,
            ),
        )
        self.proj_a = nn.Sequential(
            nn.Linear(cfg.a_input_dim, cfg.a_proj_dst_dim),
            Transformer(
                num_frames=cfg.a_input_length, save_hidden=False,
                token_len=cfg.token_length, dim=cfg.proj_input_dim,
                depth=cfg.proj_depth, heads=cfg.proj_heads, mlp_dim=cfg.proj_mlp_dim,
            ),
        )
        self.proj_v = nn.Sequential(
            nn.Linear(cfg.v_input_dim, cfg.v_proj_dst_dim),
            Transformer(
                num_frames=cfg.v_input_length, save_hidden=False,
                token_len=cfg.token_length, dim=cfg.proj_input_dim,
                depth=cfg.proj_depth, heads=cfg.proj_heads, mlp_dim=cfg.proj_mlp_dim,
            ),
        )
        self.l_encoder = Transformer(
            num_frames=cfg.token_length, save_hidden=True, token_len=None,
            dim=cfg.proj_input_dim, depth=cfg.km_biaml_depth - 1,
            heads=cfg.l_enc_heads, mlp_dim=cfg.l_enc_mlp_dim,
        )
        self.hk_tsa = HKTSA(
            dim=cfg.proj_input_dim, knowledge_dim=cfg.knowledge_dim,
            heads=cfg.proj_heads, dim_head=cfg.hk_tsa_dim_head,
            dropout=cfg.hk_tsa_dropout,
        )
        self.km_biaml = KMBiAML(
            dim=cfg.token_dim, depth=cfg.km_biaml_depth,
            heads=cfg.km_biaml_heads, dim_head=cfg.km_biaml_dim_head,
            dropout=cfg.km_biaml_dropout, knowledge_dim=cfg.knowledge_dim,
        )
        self.fusion_layer = CrossTransformer(
            source_num_frames=cfg.token_len, tgt_num_frames=cfg.token_len,
            dim=cfg.proj_input_dim, depth=cfg.fusion_layer_depth,
            heads=cfg.fusion_heads, mlp_dim=cfg.fusion_mlp_dim,
        )
        self.multimodal_fusion = nn.Sequential(
            nn.Linear(cfg.token_dim * 3, cfg.token_dim),
            nn.LayerNorm(cfg.token_dim), nn.GELU(), nn.Dropout(0.1),
        )
        self.regression_layer = nn.Linear(cfg.token_dim, 1)

    def forward(
        self, x_visual, x_audio, x_text, knowledge_dict=None,
        knowledge_tokens=None, return_attention=False,
    ):
        """Return sentiment scores, optionally with intermediate representations.

        Knowledge keys are ``emotion_cues``, ``reasoning_chain`` and
        ``prediction``. Cached tokens take precedence over raw knowledge text.
        """
        if knowledge_dict is None and knowledge_tokens is None:
            raise ValueError("Complete KCAL requires Cue, Reason and Prediction knowledge.")
        knowledge = knowledge_tokens if knowledge_tokens is not None else knowledge_dict
        levels = {"emotion_cues", "reasoning_chain", "prediction"}
        if not levels.issubset(knowledge):
            raise ValueError(f"Missing knowledge levels: {sorted(levels - set(knowledge))}")

        batch_size = x_visual.size(0)
        for name in levels:
            item = knowledge[name]
            if knowledge_tokens is not None:
                size = item["input_ids"].size(0)
            else:
                size = len(item)
            if size != batch_size:
                raise ValueError(f"Knowledge batch size mismatch for {name}: {size} != {batch_size}")

        h_hyper = repeat(self.h_hyper, "1 n d -> b n d", b=batch_size)
        x_text_hidden = self.bertmodel(x_text)
        h_l = self.proj_l(x_text_hidden)[:, :self.h_hyper.shape[1]]
        h_a = self.proj_a(x_audio)[:, :self.h_hyper.shape[1]]
        h_v = self.proj_v(x_visual)[:, :self.h_hyper.shape[1]]
        h_l, h_a, h_v, hk_tsa_aux = self.hk_tsa(
            h_l, h_a, h_v, knowledge_dict=knowledge_dict,
            knowledge_tokens=knowledge_tokens, bert_encoder=self.bertmodel,
            device=x_visual.device,
        )
        h_t_list = self.l_encoder(h_l)
        h_hyper, h_a_enhanced, h_v_enhanced = self.km_biaml(
            h_t_list, h_a, h_v, h_hyper,
            knowledge=hk_tsa_aux["knowledge_repr"]["fused"],
        )
        feat_hyper = self.fusion_layer(h_hyper, h_t_list[-1])[:, 0]
        feat_a = h_a_enhanced.mean(dim=1)
        feat_v = h_v_enhanced.mean(dim=1)
        feat = self.multimodal_fusion(torch.cat([feat_hyper, feat_a, feat_v], dim=-1))
        output = self.regression_layer(feat)
        if return_attention:
            return output, {
                "hk_tsa": hk_tsa_aux,
                "h_a_enhanced": h_a_enhanced,
                "h_v_enhanced": h_v_enhanced,
                "fusion_feat": feat.detach(),
            }
        return output


def build_model(args):
    return KCAL(args)
