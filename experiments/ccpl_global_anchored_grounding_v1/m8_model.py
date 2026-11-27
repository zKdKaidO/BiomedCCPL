"""M8 — Global-Anchored Visual Grounding (GAVG).

Architecture = M3 (pe_model.SingleBranchCCPL, variant "M3"), imported unchanged. M8 adds NO parameters.

Stage 1 (epochs 1-10): unchanged M3 stage 1 (`_forward_ungrounded`): CE(s_G, y) + SAR, context only.
Stage 2 (epochs 11-50): context frozen. For each image a single grounded forward (M3 code, unchanged
formula) yields the grounded text t_V(x, c) and the global image embedding z(x). The global text
t_G(c) is computed once from the frozen context (eval mode, no grad, deterministic) and cached.

    s_G = beta * z @ t_G^T               (detached)
    s_V = beta * <z, t_V(x, c)>
    s_F = s_G + gamma * (s_V - s_G),  gamma = 0.5 (fixed)
    L   = CE(s_F, y) + SAR(t_V, hand_feas)
"""
import torch
from torch.nn import functional as F

from pe_model import SingleBranchCCPL

import m8_common as M


def fuse(s_g, s_v, gamma=M.GAMMA):
    """Raw-logit fusion, before softmax."""
    return s_g + gamma * (s_v - s_g)


class GAVGModel(SingleBranchCCPL):
    def __init__(self, cfg, classnames, biomedclip_model):
        super().__init__(cfg, classnames, biomedclip_model, "M3")
        self.gamma = M.GAMMA
        self.register_buffer("t_global", torch.zeros(self.n_cls, 512), persistent=False)
        self.global_ready = False

    # ------------------------------------------------------------ global text
    @torch.no_grad()
    def build_global_text(self):
        """t_G(c) from the frozen context; eval mode (no dropout), no grad. Deterministic."""
        was_training = self.training
        self.eval()
        content = self.ctx_causal.unsqueeze(0).expand(self.n_cls, -1, -1)
        word_emb = torch.cat([self.prefix, content, self.suffix], dim=1)
        text_emb = self._get_text_embedding_base(word_emb)
        mask = (self.l_tokenized_prompts != 0).long().to(word_emb.device)
        ext_mask = self._get_attention_mask(mask)
        for i in range(12):
            text_emb = self.biomedclip_model.text.transformer.encoder.layer[i](text_emb, attention_mask=ext_mask)[0]
        tg = self._get_final_text_features(text_emb).float()
        self.train(was_training)
        self.t_global.copy_(tg)
        self.global_ready = True
        return self.t_global.clone()

    # ---------------------------------------------------------- grounded core
    def grounded_core(self, image):
        """Unchanged M3 grounded forward. Returns s_V [B,C], z [B,512], t_V [B,C,512]."""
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
        return logits, image_features, text_features

    # ---------------------------------------------------------------- forward
    def forward_paths(self, image):
        if not self.global_ready:
            raise RuntimeError("Global text cache not built (frozen context required)")
        s_v, z, t_v = self.grounded_core(image)
        beta = self.logit_scale.exp()
        s_g = (beta * z @ self.t_global.t()).detach()
        s_f = fuse(s_g, s_v, self.gamma)
        return {"s_G": s_g, "s_V": s_v, "s_F": s_f, "z": z, "t_V": t_v, "beta": beta}

    def forward(self, image, label=None):
        if not self.grounding_enabled:  # stage 1: unchanged M3 stage 1
            return self._forward_ungrounded(image, label)
        out = self.forward_paths(image)
        if self.training:
            out["loss_ce"] = F.cross_entropy(out["s_F"], label)
            out["loss_sar"] = self._sar(out["t_V"])
            out["loss_total"] = out["loss_ce"] + out["loss_sar"]
        return out
