"""
SAM3 模板注入模型
通过 monkey-patch Sam3Image._run_decoder 和 forward_grounding，
将模板 query 特征注入 Decoder，实现跨图零样本检测。

不修改 SAM3 原始代码，所有改动通过运行时 patch 完成。
"""
import sys
import torch
import torch.nn as nn
from pathlib import Path
from typing import Optional, Dict

# 确保 sam3 可以 import
SAM3_ROOT = Path("E:/code/sam/sam3")
if str(SAM3_ROOT) not in sys.path:
    sys.path.insert(0, str(SAM3_ROOT))

from sam3.model.sam3_image import Sam3Image
from sam3.model.model_misc import inverse_sigmoid
from sam3.model.box_ops import box_cxcywh_to_xyxy


def patch_model_for_template_injection(model: Sam3Image):
    """
    Monkey-patch Sam3Image 实例，使其支持模板 query 注入。
    调用后，model 会多出以下属性/方法：
      - model.template_queries: Tensor (N, 256) 或 None
      - model.template_ref_boxes: Tensor (N, 4) 或 None  (cxcywh, 归一化)
      - model.set_templates(queries, ref_boxes)
      - model.clear_templates()
    """
    model.template_queries = None
    model.template_ref_boxes = None

    # 保存原始方法
    original_run_decoder = model._run_decoder

    def patched_run_decoder(
        pos_embed,
        memory,
        src_mask,
        out,
        prompt,
        prompt_mask,
        encoder_out,
    ):
        bs = memory.shape[1]
        query_embed = model.transformer.decoder.query_embed.weight  # (200, 256)
        tgt = query_embed.unsqueeze(1).repeat(1, bs, 1)  # (200, bs, 256)

        num_original = tgt.shape[0]
        num_template = 0

        # 注入模板 query
        if model.template_queries is not None and model.template_queries.shape[0] > 0:
            template_q = model.template_queries.to(tgt.device)  # (N, 256)
            template_q = template_q.unsqueeze(1).repeat(1, bs, 1)  # (N, bs, 256)
            tgt = torch.cat([tgt, template_q], dim=0)  # (200+N, bs, 256)
            num_template = model.template_queries.shape[0]

        # 处理 reference_boxes
        apply_dac = model.transformer.decoder.dac and model.training
        reference_boxes = model.transformer.decoder.reference_points.weight.unsqueeze(1)
        reference_boxes = (
            reference_boxes.repeat(2, bs, 1)
            if apply_dac
            else reference_boxes.repeat(1, bs, 1)
        )
        reference_boxes = reference_boxes.sigmoid()  # (200, bs, 4)

        # 为模板 query 添加 reference_boxes
        if num_template > 0 and model.template_ref_boxes is not None:
            tmpl_boxes = model.template_ref_boxes.to(reference_boxes.device)  # (N, 4)
            tmpl_boxes = tmpl_boxes.unsqueeze(1).repeat(1, bs, 1)  # (N, bs, 4)
            reference_boxes = torch.cat([reference_boxes, tmpl_boxes], dim=0)
        elif num_template > 0:
            # 没有指定 ref_boxes，用 0.5 居中的默认框
            default_boxes = torch.full(
                (num_template, bs, 4), 0.5, device=reference_boxes.device
            )
            reference_boxes = torch.cat([reference_boxes, default_boxes], dim=0)

        # 调用 Decoder
        hs, ref_boxes_out, dec_presence_out, dec_presence_feats = (
            model.transformer.decoder(
                tgt=tgt,
                memory=memory,
                memory_key_padding_mask=src_mask,
                pos=pos_embed,
                reference_boxes=reference_boxes,
                level_start_index=encoder_out["level_start_index"],
                spatial_shapes=encoder_out["spatial_shapes"],
                valid_ratios=encoder_out["valid_ratios"],
                tgt_mask=None,
                memory_text=prompt,
                text_attention_mask=prompt_mask,
                apply_dac=apply_dac,
            )
        )

        hs = hs.transpose(1, 2)  # seq-first to batch-first
        ref_boxes_out = ref_boxes_out.transpose(1, 2)
        if dec_presence_out is not None:
            dec_presence_out = dec_presence_out.transpose(1, 2)

        # 保存模板 query 的输出（用于后续提取）
        if num_template > 0:
            out["template_hs"] = hs[:, :, num_original:num_original + num_template]
            out["template_ref_boxes"] = ref_boxes_out[:, :, num_original:num_original + num_template]
            if dec_presence_out is not None:
                out["template_presence"] = dec_presence_out[:, :, num_original:num_original + num_template]

        out["presence_feats"] = dec_presence_feats
        model._update_scores_and_boxes(
            out,
            hs,
            ref_boxes_out,
            prompt,
            prompt_mask,
            dec_presence_out=dec_presence_out,
        )
        return out, hs

    def set_templates(queries: torch.Tensor, ref_boxes: Optional[torch.Tensor] = None):
        """
        设置模板 query。
        queries: (N, 256) — 从 build_templates 提取的 Decoder query 特征
        ref_boxes: (N, 4) — 对应的归一化 cxcywh 框坐标（可选）
        """
        model.template_queries = queries
        model.template_ref_boxes = ref_boxes

    def clear_templates():
        model.template_queries = None
        model.template_ref_boxes = None

    # Patch
    model._run_decoder = patched_run_decoder
    model.set_templates = set_templates
    model.clear_templates = clear_templates

    return model


def extract_query_features(model: Sam3Image, out: dict, pred_boxes: torch.Tensor,
                           target_box_xyxy: torch.Tensor) -> torch.Tensor:
    """
    从推理结果中提取与目标框 IoU 最高的 query 特征。

    Args:
        model: Sam3Image 模型
        out: forward_grounding 的输出 dict（包含 "queries"）
        pred_boxes: 预测框 (N, 4) xyxy 格式，像素坐标
        target_box_xyxy: 目标框 (4,) xyxy 格式，像素坐标

    Returns:
        最匹配的 query 特征向量 (256,)
    """
    from torchvision.ops import box_iou

    if pred_boxes.dim() == 3:
        pred_boxes = pred_boxes.squeeze(0)

    target = target_box_xyxy.unsqueeze(0).to(pred_boxes.device)  # (1, 4)
    ious = box_iou(pred_boxes, target).squeeze(1)  # (N,)
    best_idx = ious.argmax().item()

    queries = out["queries"]  # (batch, num_queries, 256)
    if queries.dim() == 3:
        queries = queries.squeeze(0)

    return queries[best_idx]  # (256,)
