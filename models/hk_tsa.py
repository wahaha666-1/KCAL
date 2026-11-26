"""Hierarchical Knowledge-Guided Text Semantic Alignment (HK-TSA).

Encodes affective Cue, Reason and Prediction knowledge and refines text only.
The dictionary keys match the existing knowledge JSON and token caches.
"""
import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange, repeat

class KnowledgeEncoder(nn.Module):

    def __init__(self, text_dim=768, hidden_dim=128, output_dim=128):
        super().__init__()
        self.num_levels = sum([True, True, True])
        assert self.num_levels > 0, '至少需要使用一种知识'
        self.emotion_cues_proj = nn.Sequential(nn.Linear(text_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Linear(hidden_dim, output_dim))
        self.reasoning_chain_proj = nn.Sequential(nn.Linear(text_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Linear(hidden_dim, output_dim))
        self.prediction_proj = nn.Sequential(nn.Linear(text_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Linear(hidden_dim, output_dim))
        self.knowledge_fusion = nn.MultiheadAttention(embed_dim=output_dim, num_heads=4, dropout=0.1, batch_first=True)

    def forward(self, knowledge_dict, bert_encoder, device):
        if 'causal' in knowledge_dict and 'reasoning_chain' not in knowledge_dict:
            knowledge_dict['reasoning_chain'] = knowledge_dict['causal']
        if 'reasoning' in knowledge_dict and 'reasoning_chain' not in knowledge_dict:
            knowledge_dict['reasoning_chain'] = knowledge_dict['reasoning']
        if 'detail' in knowledge_dict and 'emotion_cues' not in knowledge_dict:
            knowledge_dict['emotion_cues'] = knowledge_dict['detail']
        if 'global' in knowledge_dict and 'prediction' not in knowledge_dict:
            knowledge_dict['prediction'] = knowledge_dict['global']
        for key in ['reasoning_chain', 'emotion_cues', 'prediction']:
            if key in knowledge_dict:
                batch_size = len(knowledge_dict[key])
                break
        knowledge_list = []
        result = {}
        if 'emotion_cues' in knowledge_dict:
            k_emotion = self._encode_text(knowledge_dict['emotion_cues'], bert_encoder, device)
            k_emotion_proj = self.emotion_cues_proj(k_emotion)
            knowledge_list.append(k_emotion_proj)
            result['emotion_cues'] = k_emotion_proj
        if 'reasoning_chain' in knowledge_dict:
            k_reasoning = self._encode_text(knowledge_dict['reasoning_chain'], bert_encoder, device)
            k_reasoning_proj = self.reasoning_chain_proj(k_reasoning)
            knowledge_list.append(k_reasoning_proj)
            result['reasoning_chain'] = k_reasoning_proj
        if 'prediction' in knowledge_dict:
            k_prediction = self._encode_text(knowledge_dict['prediction'], bert_encoder, device)
            k_prediction_proj = self.prediction_proj(k_prediction)
            knowledge_list.append(k_prediction_proj)
            result['prediction'] = k_prediction_proj
        knowledge_seq = torch.stack(knowledge_list, dim=1)
        knowledge_fused, _ = self.knowledge_fusion(knowledge_seq, knowledge_seq, knowledge_seq)
        result['fused'] = knowledge_fused.mean(dim=1)
        result['hierarchical'] = knowledge_fused
        return result

    def _encode_text(self, text_list, bert_encoder, device):
        tokenizer = bert_encoder.get_tokenizer()
        encoding = tokenizer(text_list, padding='max_length', truncation=True, max_length=128, return_tensors='pt').to(device)
        input_ids = encoding['input_ids']
        attention_mask = encoding['attention_mask']
        token_type_ids = encoding.get('token_type_ids', torch.zeros_like(input_ids))
        text_tensor = torch.stack([input_ids, attention_mask, token_type_ids], dim=1).to(device)
        return bert_encoder(text_tensor)[:, 0, :]

class KnowledgeGuidedTextAttention(nn.Module):

    def __init__(self, dim, heads=8, dim_head=64, dropout=0.1):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** (-0.5)
        self.to_q_knowledge = nn.Linear(dim, inner_dim, bias=False)
        self.to_k_modal = nn.Linear(dim, inner_dim, bias=False)
        self.to_v_modal = nn.Linear(dim, inner_dim, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))

    def forward(self, knowledge, modal_features):
        b, seq_len, _ = modal_features.shape
        if knowledge.dim() == 3:
            k_q = self.to_q_knowledge(knowledge)
            k_q = rearrange(k_q, 'b n (h d) -> b h n d', h=self.heads)
        else:
            k_q = self.to_q_knowledge(knowledge)
            k_q = rearrange(k_q, 'b (h d) -> b h 1 d', h=self.heads)
        k_k = self.to_k_modal(modal_features)
        k_v = self.to_v_modal(modal_features)
        k_k = rearrange(k_k, 'b n (h d) -> b h n d', h=self.heads)
        k_v = rearrange(k_v, 'b n (h d) -> b h n d', h=self.heads)
        if knowledge.dim() == 3:
            dots = torch.einsum('b h i d, b h j d -> b h i j', k_q, k_k) * self.scale
            attn = F.softmax(dots, dim=-1)
            out = torch.einsum('b h i j, b h j d -> b h i d', attn, k_v)
            out = out.mean(dim=2)
            out = rearrange(out, 'b h d -> b (h d)')
        else:
            dots = torch.einsum('b h i d, b h j d -> b h i j', k_q, k_k) * self.scale
            attn = F.softmax(dots, dim=-1)
            out = torch.einsum('b h i j, b h j d -> b h i d', attn, k_v)
            out = rearrange(out, 'b h n d -> b n (h d)')
            out = out.squeeze(1)
        self.last_attn = attn.detach()
        return self.to_out(out)

class HKTSA(nn.Module):

    def __init__(self, dim=128, knowledge_dim=128, heads=8, dim_head=64, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.knowledge_dim = knowledge_dim
        self.knowledge_encoder = KnowledgeEncoder(text_dim=768, hidden_dim=knowledge_dim, output_dim=knowledge_dim)
        self.num_levels = sum([True, True, True])
        self.token_emotion_proj = nn.Sequential(nn.Linear(768, knowledge_dim), nn.LayerNorm(knowledge_dim), nn.GELU())
        self.token_reasoning_proj = nn.Sequential(nn.Linear(768, knowledge_dim), nn.LayerNorm(knowledge_dim), nn.GELU())
        self.token_prediction_proj = nn.Sequential(nn.Linear(768, knowledge_dim), nn.LayerNorm(knowledge_dim), nn.GELU())
        self.token_fusion = nn.MultiheadAttention(embed_dim=knowledge_dim, num_heads=4, dropout=0.1, batch_first=True)
        self.knowledge_guided_text = KnowledgeGuidedTextAttention(dim=dim, heads=heads, dim_head=dim_head, dropout=dropout)
        if knowledge_dim != dim:
            self.knowledge_to_modal_for_attn = nn.Linear(knowledge_dim, dim)
        else:
            self.knowledge_to_modal_for_attn = None
        self.knowledge_to_modal = nn.Linear(knowledge_dim, dim)
        self.enhance_text = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(dropout))
        self.alignment_weight = nn.Parameter(torch.tensor(0.5))

    def _process_knowledge_tokens(self, knowledge_tokens, bert_encoder, device):
        knowledge_list = []

        def encode_tokens(tokens_dict):
            input_ids = tokens_dict['input_ids'].to(device)
            attention_mask = tokens_dict['attention_mask'].to(device)
            token_type_ids = tokens_dict['token_type_ids'].to(device)
            text_tensor = torch.stack([input_ids, attention_mask, token_type_ids], dim=1)
            hidden_states = bert_encoder(text_tensor)
            return hidden_states[:, 0, :]
        if 'emotion_cues' in knowledge_tokens:
            emb = encode_tokens(knowledge_tokens['emotion_cues'])
            proj = self.token_emotion_proj(emb)
            knowledge_list.append(proj)
        if 'reasoning_chain' in knowledge_tokens:
            emb = encode_tokens(knowledge_tokens['reasoning_chain'])
            proj = self.token_reasoning_proj(emb)
            knowledge_list.append(proj)
        if 'prediction' in knowledge_tokens:
            emb = encode_tokens(knowledge_tokens['prediction'])
            proj = self.token_prediction_proj(emb)
            knowledge_list.append(proj)
        knowledge_seq = torch.stack(knowledge_list, dim=1)
        knowledge_fused, _ = self.token_fusion(knowledge_seq, knowledge_seq, knowledge_seq)
        return {'fused': knowledge_fused.mean(dim=1), 'hierarchical': knowledge_fused}

    def forward(self, h_text, h_audio, h_video, knowledge_dict=None, knowledge_tokens=None, bert_encoder=None, device=None):
        if knowledge_dict is None and knowledge_tokens is None:
            raise ValueError('HK-TSA requires hierarchical affective knowledge.')
        if knowledge_tokens is not None:
            knowledge_repr = self._process_knowledge_tokens(knowledge_tokens, bert_encoder, device)
        else:
            knowledge_repr = self.knowledge_encoder(knowledge_dict, bert_encoder, device)
        k_fused = knowledge_repr['fused']
        k_hierarchical = knowledge_repr['hierarchical']
        k_modal = self.knowledge_to_modal(k_fused)
        if self.knowledge_to_modal_for_attn is not None:
            k_hierarchical_modal = self.knowledge_to_modal_for_attn(k_hierarchical)
        else:
            k_hierarchical_modal = k_hierarchical
        text_aligned = self.knowledge_guided_text(k_hierarchical_modal, h_text)
        h_text_mean = h_text.mean(dim=1)
        h_text_enhanced = self.enhance_text(h_text_mean + text_aligned + k_modal)
        seq_len = h_text.size(1)
        h_text_enhanced = h_text_enhanced.unsqueeze(1).expand(-1, seq_len, -1)
        h_text_out = h_text + self.alignment_weight * h_text_enhanced
        aux_info = {'knowledge_repr': knowledge_repr, 'text_aligned': text_aligned}
        return (h_text_out, h_audio, h_video, aux_info)
