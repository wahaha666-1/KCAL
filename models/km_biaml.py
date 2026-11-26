"""Knowledge-Modulated Bidirectional Adaptive Multimodal Learning (KM-BiAML).

Each BCMI unit computes T-to-A, A-to-T, T-to-V and V-to-T attention.
Four knowledge-conditioned gates scale the corresponding attention outputs.
"""
import torch
from torch import nn, einsum
from einops import rearrange

class BCMI(nn.Module):

    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0, knowledge_dim=128):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** (-0.5)
        self.attend = nn.Softmax(dim=-1)
        self.to_q_t2a = nn.Linear(dim, inner_dim, bias=False)
        self.to_k_a = nn.Linear(dim, inner_dim, bias=False)
        self.to_v_a = nn.Linear(dim, inner_dim, bias=False)
        self.to_q_a2t = nn.Linear(dim, inner_dim, bias=False)
        self.to_k_t_a = nn.Linear(dim, inner_dim, bias=False)
        self.to_v_t_a = nn.Linear(dim, inner_dim, bias=False)
        self.to_q_t2v = nn.Linear(dim, inner_dim, bias=False)
        self.to_k_v = nn.Linear(dim, inner_dim, bias=False)
        self.to_v_v = nn.Linear(dim, inner_dim, bias=False)
        self.to_q_v2t = nn.Linear(dim, inner_dim, bias=False)
        self.to_k_t_v = nn.Linear(dim, inner_dim, bias=False)
        self.to_v_t_v = nn.Linear(dim, inner_dim, bias=False)
        self.to_out_hyper = nn.Sequential(nn.Linear(inner_dim * 2, dim, bias=True), nn.Dropout(dropout))
        self.to_out_a = nn.Sequential(nn.Linear(inner_dim, dim, bias=True), nn.Dropout(dropout))
        self.to_out_v = nn.Sequential(nn.Linear(inner_dim, dim, bias=True), nn.Dropout(dropout))
        self.knowledge_to_weights = nn.Sequential(nn.Linear(knowledge_dim, dim), nn.GELU(), nn.Linear(dim, 4), nn.Sigmoid())

    def forward(self, h_t, h_a, h_v, h_hyper, knowledge):
        b, n, _, h = (*h_t.shape, self.heads)
        q_t2a = rearrange(self.to_q_t2a(h_t), 'b n (h d) -> b h n d', h=h)
        k_a = rearrange(self.to_k_a(h_a), 'b n (h d) -> b h n d', h=h)
        v_a = rearrange(self.to_v_a(h_a), 'b n (h d) -> b h n d', h=h)
        dots_t2a = einsum('b h i d, b h j d -> b h i j', q_t2a, k_a) * self.scale
        attn_t2a = self.attend(dots_t2a)
        out_t2a = einsum('b h i j, b h j d -> b h i d', attn_t2a, v_a)
        out_t2a = rearrange(out_t2a, 'b h n d -> b n (h d)')
        q_a2t = rearrange(self.to_q_a2t(h_a), 'b n (h d) -> b h n d', h=h)
        k_t_a = rearrange(self.to_k_t_a(h_t), 'b n (h d) -> b h n d', h=h)
        v_t_a = rearrange(self.to_v_t_a(h_t), 'b n (h d) -> b h n d', h=h)
        dots_a2t = einsum('b h i d, b h j d -> b h i j', q_a2t, k_t_a) * self.scale
        attn_a2t = self.attend(dots_a2t)
        out_a2t = einsum('b h i j, b h j d -> b h i d', attn_a2t, v_t_a)
        out_a2t = rearrange(out_a2t, 'b h n d -> b n (h d)')
        q_t2v = rearrange(self.to_q_t2v(h_t), 'b n (h d) -> b h n d', h=h)
        k_v = rearrange(self.to_k_v(h_v), 'b n (h d) -> b h n d', h=h)
        v_v = rearrange(self.to_v_v(h_v), 'b n (h d) -> b h n d', h=h)
        dots_t2v = einsum('b h i d, b h j d -> b h i j', q_t2v, k_v) * self.scale
        attn_t2v = self.attend(dots_t2v)
        out_t2v = einsum('b h i j, b h j d -> b h i d', attn_t2v, v_v)
        out_t2v = rearrange(out_t2v, 'b h n d -> b n (h d)')
        q_v2t = rearrange(self.to_q_v2t(h_v), 'b n (h d) -> b h n d', h=h)
        k_t_v = rearrange(self.to_k_t_v(h_t), 'b n (h d) -> b h n d', h=h)
        v_t_v = rearrange(self.to_v_t_v(h_t), 'b n (h d) -> b h n d', h=h)
        dots_v2t = einsum('b h i d, b h j d -> b h i j', q_v2t, k_t_v) * self.scale
        attn_v2t = self.attend(dots_v2t)
        out_v2t = einsum('b h i j, b h j d -> b h i d', attn_v2t, v_t_v)
        out_v2t = rearrange(out_v2t, 'b h n d -> b n (h d)')
        self.last_attn = {'t2a': attn_t2a.detach(), 'a2t': attn_a2t.detach(), 't2v': attn_t2v.detach(), 'v2t': attn_v2t.detach()}
        weights = self.knowledge_to_weights(knowledge)
        w_t2a = weights[:, 0:1].unsqueeze(-1)
        w_a2t = weights[:, 1:2].unsqueeze(-1)
        w_t2v = weights[:, 2:3].unsqueeze(-1)
        w_v2t = weights[:, 3:4].unsqueeze(-1)
        out_t2a = out_t2a * w_t2a
        out_a2t = out_a2t * w_a2t
        out_t2v = out_t2v * w_t2v
        out_v2t = out_v2t * w_v2t
        h_hyper_shift = self.to_out_hyper(torch.cat([out_t2a, out_t2v], dim=-1))
        h_hyper = h_hyper + h_hyper_shift
        h_a_shift = self.to_out_a(out_a2t)
        h_a = h_a + h_a_shift
        h_v_shift = self.to_out_v(out_v2t)
        h_v = h_v + h_v_shift
        return (h_hyper, h_a, h_v)

class PreNormBCMI(nn.Module):

    def __init__(self, dim, fn):
        super().__init__()
        self.norm_t = nn.LayerNorm(dim)
        self.norm_a = nn.LayerNorm(dim)
        self.norm_v = nn.LayerNorm(dim)
        self.norm_hyper = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, h_t, h_a, h_v, h_hyper, knowledge):
        h_t = self.norm_t(h_t)
        h_a = self.norm_a(h_a)
        h_v = self.norm_v(h_v)
        h_hyper = self.norm_hyper(h_hyper)
        return self.fn(h_t, h_a, h_v, h_hyper, knowledge)

class KMBiAML(nn.Module):

    def __init__(self, dim, depth, heads, dim_head, dropout=0.0, knowledge_dim=128):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(PreNormBCMI(dim, BCMI(dim, heads=heads, dim_head=dim_head, dropout=dropout, knowledge_dim=knowledge_dim)))

    def forward(self, h_t_list, h_a, h_v, h_hyper, knowledge):
        for i, layer in enumerate(self.layers):
            h_hyper, h_a, h_v = layer(h_t_list[i], h_a, h_v, h_hyper, knowledge)
        return (h_hyper, h_a, h_v)
