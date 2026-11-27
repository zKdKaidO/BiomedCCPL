"""M1/M2/M3 single-branch CCPL variants. Isolated; the original trainer is untouched.

M1: original BiomedCCPL with the non-causal branch removed (ctx_non_causal,
    crossattention_layer_nc, NEM, ORTHO and the non-causal text pass).
M2: M1 with each 768D/12-head MultiheadAttention replaced by a 768->128 (2x64)
    bottleneck cross-attention, output projected back to 768.
M3: M2 architecture; two-stage optimisation handled by the runner via
    `set_stage(1|2)`. Stage 1 disables grounding (ungrounded CoOp-style text).

Helper methods (_get_text_embedding_base, _get_attention_mask,
_get_final_text_features, _get_final_image_features) are inherited unchanged
from the original CustomCLIP.
"""
import copy
import math

import torch
import torch.nn as nn
from torch.nn import functional as F

from trainers.biomedccpl import CustomCLIP, LayerNorm
from trainers.prompt_templates import CUSTOM_TEMPLATES
from open_clip import get_tokenizer

MODEL_HUB = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"


class BottleneckCrossAttention(nn.Module):
    """Q,K,V: 768->128 (bias); 2 heads x 64; softmax over prototypes; O: 128->768 (bias).

    Initialisation mirrors nn.MultiheadAttention's policy: xavier_uniform_ input
    projections with zero bias, default Linear weight init for the output
    projection with zero bias.
    """

    def __init__(self, embed_dim=768, inner_dim=128, num_heads=2):
        super().__init__()
        assert inner_dim % num_heads == 0
        self.embed_dim, self.inner_dim, self.num_heads = embed_dim, inner_dim, num_heads
        self.head_dim = inner_dim // num_heads
        self.q_proj = nn.Linear(embed_dim, inner_dim, bias=True)
        self.k_proj = nn.Linear(embed_dim, inner_dim, bias=True)
        self.v_proj = nn.Linear(embed_dim, inner_dim, bias=True)
        self.out_proj = nn.Linear(inner_dim, embed_dim, bias=True)
        for lin in (self.q_proj, self.k_proj, self.v_proj):
            nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, query, key, value):
        b, c, _ = query.shape
        p = key.shape[1]
        h, d = self.num_heads, self.head_dim
        q = self.q_proj(query).view(b, c, h, d).transpose(1, 2)  # B,h,C,64
        k = self.k_proj(key).view(b, p, h, d).transpose(1, 2)    # B,h,P,64
        v = self.v_proj(value).view(b, p, h, d).transpose(1, 2)  # B,h,P,64
        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d), dim=-1)  # over prototypes
        u = torch.matmul(attn, v).transpose(1, 2).reshape(b, c, self.inner_dim)
        return self.out_proj(u), attn


class SingleBranchCCPL(CustomCLIP):
    def __init__(self, cfg, classnames, biomedclip_model, variant):
        nn.Module.__init__(self)
        if variant not in ("M1", "M2", "M3"):
            raise ValueError(variant)
        self.variant = variant
        self.cfg = cfg
        self.n_cls = len(classnames)
        self.n_ctx = 4
        self.biomedclip_model = biomedclip_model
        self.dtype = biomedclip_model.text.transformer.dtype
        self.logit_scale = biomedclip_model.logit_scale
        self.alpha = cfg.TRAINER.BIOMEDCCPL.ALPHA
        self.protonum = cfg.TRAINER.BIOMEDCCPL.PROTONUM
        self.crosslayers = list(cfg.TRAINER.BIOMEDCCPL.CROSSLAYERS)
        self.semantic = None
        self._srcr_p1_controller = None
        assert cfg.INPUT.SIZE[0] == 224

        # --- identical to original CustomCLIP anchor/context construction ---
        with torch.no_grad():
            device = self.biomedclip_model.logit_scale.device
            tokenizer = get_tokenizer(MODEL_HUB)
            anchor_model = self.biomedclip_model.float().eval().to(device)
            clean = [name.replace("_", " ") for name in classnames]
            template = CUSTOM_TEMPLATES[cfg.DATASET.NAME]
            tokenized = torch.cat([tokenizer(template.format(c)) for c in clean]).to(device)
            hand_feas = anchor_model.encode_text(tokenized)
            self.register_buffer("hand_feas", hand_feas / hand_feas.norm(dim=-1, keepdim=True), persistent=False)
            self.register_buffer("l_tokenized_prompts", tokenized.clone(), persistent=False)
            x = anchor_model.text.transformer.embeddings.word_embeddings(self.l_tokenized_prompts)
            self.register_buffer("prefix", x[:, :1, :], persistent=False)
            ctx_vectors = x[0, 1: 1 + self.n_ctx, :].clone().detach()
            self.register_buffer("suffix", x[:, 1 + self.n_ctx:, :], persistent=False)

        self.ctx_causal = nn.Parameter(ctx_vectors.clone())
        # The original constructor draws noise for ctx_non_causal here. The draw is
        # reproduced and discarded so that every later initialisation (prototype
        # learners, causal attention) consumes the identical RNG stream as M0.
        _ = torch.randn_like(ctx_vectors) * 0.01

        single_prototype_learner = nn.Sequential(
            nn.Linear(768, 256, bias=False),
            LayerNorm(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, self.protonum, bias=False),
        )
        self.prototype_learner = nn.ModuleList(
            [copy.deepcopy(single_prototype_learner) for _ in range(len(self.crosslayers))])
        if variant == "M1":
            single_att = nn.MultiheadAttention(embed_dim=768, num_heads=768 // 64, batch_first=True)
        else:
            single_att = BottleneckCrossAttention(768, 128, 2)
        # Same policy as the original: one constructed module deep-copied per stage
        # (separate parameters, identical initial values).
        self.crossattention_layer = nn.ModuleList(
            [copy.deepcopy(single_att) for _ in range(len(self.crosslayers))])
        self.grounding_enabled = True
        self.stage = None

    # ------------------------------------------------------------------ params
    def context_params(self):
        return [self.ctx_causal]

    def grounding_params(self):
        return list(self.prototype_learner.parameters()) + list(self.crossattention_layer.parameters())

    def adaptable_named(self):
        return [(n, p) for n, p in self.named_parameters()
                if n == "ctx_causal" or n.startswith("prototype_learner.") or n.startswith("crossattention_layer.")]

    def freeze_all_but_adaptable(self):
        for p in self.parameters():
            p.requires_grad_(False)
        for _, p in self.adaptable_named():
            p.requires_grad_(True)
        self.grounding_enabled = True
        self.stage = None

    def set_stage(self, stage):
        """M3 only. Stage 1: context only, grounding disabled. Stage 2: context frozen."""
        if self.variant != "M3":
            raise RuntimeError("Stages apply to M3 only")
        for p in self.parameters():
            p.requires_grad_(False)
        if stage == 1:
            for p in self.context_params():
                p.requires_grad_(True)
            self.grounding_enabled = False
        elif stage == 2:
            for p in self.grounding_params():
                p.requires_grad_(True)
            self.grounding_enabled = True
        else:
            raise ValueError(stage)
        self.stage = stage

    # ----------------------------------------------------------------- forward
    def _sar(self, text_features):
        target = self.hand_feas
        if text_features.dim() == 3:
            target = target.unsqueeze(0).expand_as(text_features)
        return F.mse_loss(text_features, target)

    def forward(self, image, label=None):
        if self.grounding_enabled:
            return self._forward_grounded(image, label)
        return self._forward_ungrounded(image, label)

    def _visual_prefix(self, image):
        trunk = self.biomedclip_model.visual.trunk
        emb = trunk.patch_embed(image)
        emb = torch.cat((trunk.cls_token.expand(emb.shape[0], -1, -1), emb), dim=1)
        return emb + trunk.pos_embed

    def _forward_grounded(self, image, label=None):
        logit_scale = self.logit_scale.exp()
        batch_size = image.shape[0]
        content = self.ctx_causal.unsqueeze(0).expand(self.n_cls, -1, -1)
        word_emb = torch.cat([self.prefix, content, self.suffix], dim=1)
        text_emb = self._get_text_embedding_base(word_emb)
        seq_len = text_emb.shape[1]
        text_emb = text_emb.unsqueeze(0).expand(batch_size, -1, -1, -1).reshape(batch_size * self.n_cls, seq_len, -1)
        mask = (self.l_tokenized_prompts != 0).long().to(image.device).repeat(batch_size, 1)
        ext_mask = self._get_attention_mask(mask)
        image_emb = self._visual_prefix(image)
        counter = 0
        for i in range(12):
            text_emb = self.biomedclip_model.text.transformer.encoder.layer[i](text_emb, attention_mask=ext_mask)[0]
            image_emb = self.biomedclip_model.visual.trunk.blocks[i](image_emb)
            if i in self.crosslayers:
                w_score = self.prototype_learner[counter](image_emb[:, 1:, :])
                w_soft = F.softmax(w_score, dim=1)
                prototype = torch.matmul(w_soft.transpose(1, 2), image_emb[:, 1:, :])  # B,14,768
                tb = text_emb.reshape(batch_size, self.n_cls, seq_len, -1)
                att_out, _ = self.crossattention_layer[counter](query=tb[:, :, 0, :], key=prototype, value=prototype)
                cls_feat = self.alpha * tb[:, :, 0, :] + (1 - self.alpha) * att_out
                text_emb = torch.cat([cls_feat.unsqueeze(2), tb[:, :, 1:, :]], dim=2).reshape(
                    batch_size * self.n_cls, seq_len, -1)
                counter += 1
        text_features = self._get_final_text_features(text_emb).reshape(batch_size, self.n_cls, -1)
        image_features = self._get_final_image_features(image_emb)
        logits = logit_scale * torch.einsum("bd,bcd->bc", image_features, text_features)
        if self.training:
            loss_ce = F.cross_entropy(logits, label)
            loss_sar = self._sar(text_features)
            return logits, loss_ce + loss_sar, loss_ce, loss_sar
        return logits

    def _forward_ungrounded(self, image, label=None):
        """M3 Stage 1: frozen global image embedding vs. ctx+classname text, no grounding."""
        logit_scale = self.logit_scale.exp()
        content = self.ctx_causal.unsqueeze(0).expand(self.n_cls, -1, -1)
        word_emb = torch.cat([self.prefix, content, self.suffix], dim=1)
        text_emb = self._get_text_embedding_base(word_emb)
        mask = (self.l_tokenized_prompts != 0).long().to(image.device)
        ext_mask = self._get_attention_mask(mask)
        image_emb = self._visual_prefix(image)
        for i in range(12):
            text_emb = self.biomedclip_model.text.transformer.encoder.layer[i](text_emb, attention_mask=ext_mask)[0]
            image_emb = self.biomedclip_model.visual.trunk.blocks[i](image_emb)
        text_features = self._get_final_text_features(text_emb)  # C,512
        image_features = self._get_final_image_features(image_emb)  # B,512
        logits = logit_scale * image_features @ text_features.t()
        if self.training:
            loss_ce = F.cross_entropy(logits, label)
            loss_sar = self._sar(text_features)
            return logits, loss_ce + loss_sar, loss_ce, loss_sar
        return logits
