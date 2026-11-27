"""M5 = M3 + fixed medical-knowledge supervision of the context during Stage 1 only.

Constructed as the unmodified pe_model.SingleBranchCCPL('M3') (same parameters, init RNG
path, stage switching, grounded forward, SAR). The bank is a fixed non-persistent buffer,
never a parameter, never saved in checkpoints and never used at inference (evaluation builds
a plain M3-architecture SingleBranchCCPL). Stage 1 adds:
  L_SCCM = mean_c 0.5*||t_c - m_c||^2,  m_c = normalize(mean_j m_cj)
  L_KDSP = KL(p_teacher || p_student), T=1, teacher from per-image, per-class MAD-filtered
           description means (label-free), fully detached.
"""
import torch
from torch.nn import functional as F

from pe_model import SingleBranchCCPL
import kg_common as G


def mad_select(sims):
    """sims [B, C, J] -> boolean keep mask [B, C, J] (median +/- 3 * 1.4826 * MAD, per image and class).
    Fallback to all descriptions if J < 3, MAD == 0 or the filtered set is empty."""
    J = sims.shape[-1]
    if J < 3:
        return torch.ones_like(sims, dtype=torch.bool)
    med = torch.quantile(sims, 0.5, dim=-1, keepdim=True)
    dev = (sims - med).abs()
    mad = torch.quantile(dev, 0.5, dim=-1, keepdim=True)
    keep = dev <= G.MAD_K * G.MAD_SCALE * mad
    fallback = (mad == 0) | (keep.sum(-1, keepdim=True) == 0)
    return keep | fallback.expand_as(keep)


class KnowledgeGuidedCCPL(SingleBranchCCPL):
    def __init__(self, cfg, classnames, biomedclip_model, bank):
        super().__init__(cfg, classnames, biomedclip_model, "M3")
        self.variant_label = "M5"
        bank = bank.detach().float()
        self.register_buffer("med_bank", bank, persistent=False)  # [C, J, 512]
        m = bank.mean(1)
        self.register_buffer("med_mean", m / m.norm(dim=-1, keepdim=True), persistent=False)  # [C, 512]
        self.knowledge_enabled = False
        self.last = {}

    def set_stage(self, stage):
        super().set_stage(stage)
        self.knowledge_enabled = stage == 1  # medical supervision exists in Stage 1 only

    def _forward_ungrounded(self, image, label=None):
        if not (self.training and self.knowledge_enabled):
            return super()._forward_ungrounded(image, label)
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
        t = self._get_final_text_features(text_emb)    # C,512 (normalized)
        z = self._get_final_image_features(image_emb)  # B,512 (normalized)
        logits = logit_scale * z @ t.t()
        loss_ce = F.cross_entropy(logits, label)
        loss_sar = self._sar(t)
        loss_sccm = (0.5 * (t - self.med_mean).pow(2).sum(-1)).mean()
        with torch.no_grad():  # teacher path fully detached
            zd = z.detach()
            sims = torch.einsum("bd,cjd->bcj", zd, self.med_bank)
            keep = mad_select(sims)
            sel = (self.med_bank.unsqueeze(0) * keep.unsqueeze(-1)).sum(2) / keep.sum(-1, keepdim=True)
            sel = sel / sel.norm(dim=-1, keepdim=True)  # B,C,512
            t_logits = logit_scale.detach() * torch.einsum("bd,bcd->bc", zd, sel)
            p_t = F.softmax(t_logits / G.KD_T, dim=-1)
        loss_kdsp = F.kl_div(F.log_softmax(logits / G.KD_T, dim=-1), p_t, reduction="batchmean")
        total = loss_ce + loss_sar + G.LAMBDA_SCCM * loss_sccm + G.LAMBDA_KDSP * loss_kdsp
        kept = keep.sum(-1).float()  # B,C
        self.last = {"loss_sccm": loss_sccm, "loss_kdsp": loss_kdsp, "retained_mean": kept.mean().item(),
                     "retained_min": kept.min().item(), "retained_per_class": kept.mean(0).tolist(),
                     "teacher_acc": float((t_logits.argmax(-1) == label).float().mean() * 100)}
        return logits, total, loss_ce, loss_sar
