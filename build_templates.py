"""
离线阶段：从标注图片中提取 SAM3 Decoder query 特征，存入模板数据库。

标注文件格式 (annotations.json):
[
    {
        "image": "path/to/image.jpg",
        "defect_type": "scratch",
        "boxes": [
            {"x1": 100, "y1": 200, "x2": 300, "y2": 400}
        ]
    },
    ...
]

用法:
    python build_templates.py --annotations annotations.json --checkpoint sam3.pt --db templates.db
"""
import sys
import json
import argparse
from pathlib import Path

import torch
from PIL import Image

SAM3_ROOT = Path("E:/code/sam/sam3")
if str(SAM3_ROOT) not in sys.path:
    sys.path.insert(0, str(SAM3_ROOT))

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model import box_ops

from template_manager import TemplateManager
from sam3_template_model import extract_query_features


def build_templates(annotations_path: str, checkpoint_path: str, db_path: str,
                    device: str = "cuda", bpe_path: str = None):
    # 加载模型
    print(f"加载模型: {checkpoint_path}")
    if bpe_path is None:
        bpe_path = str(SAM3_ROOT / "assets" / "bpe_simple_vocab_16e6.txt.gz")

    model = build_sam3_image_model(
        checkpoint_path=checkpoint_path,
        bpe_path=bpe_path,
        device=device,
        eval_mode=True,
    )
    processor = Sam3Processor(model, device=device)

    # 加载标注
    with open(annotations_path, "r", encoding="utf-8") as f:
        annotations = json.load(f)

    # 初始化数据库
    tm = TemplateManager(db_path)
    total_saved = 0

    for ann in annotations:
        image_path = ann["image"]
        defect_type = ann["defect_type"]
        boxes = ann["boxes"]

        print(f"\n处理: {image_path} ({defect_type}, {len(boxes)} 个框)")

        image = Image.open(image_path).convert("RGB")
        img_w, img_h = image.size

        with torch.inference_mode():
            # 编码图片
            state = processor.set_image(image)

            for box_info in boxes:
                x1, y1, x2, y2 = box_info["x1"], box_info["y1"], box_info["x2"], box_info["y2"]

                # 归一化为 cxcywh
                cx = (x1 + x2) / 2.0 / img_w
                cy = (y1 + y2) / 2.0 / img_h
                bw = (x2 - x1) / img_w
                bh = (y2 - y1) / img_h
                norm_box = [cx, cy, bw, bh]

                # 添加正样本框 prompt 并推理
                state = processor.set_image(image)  # 重置
                state = processor.add_geometric_prompt(box=norm_box, label=True, state=state)

                # 从 forward_grounding 的中间结果提取 query 特征
                # state 里有 boxes 和 scores，但我们需要 out["queries"]
                # 重新跑一次 forward_grounding 来拿 queries
                if "geometric_prompt" not in state:
                    state["geometric_prompt"] = model._get_dummy_prompt()

                find_stage = processor.find_stage
                out = model.forward_grounding(
                    backbone_out=state["backbone_out"],
                    find_input=find_stage,
                    geometric_prompt=state["geometric_prompt"],
                    find_target=None,
                )

                # 获取预测框 (xyxy, 像素坐标)
                pred_boxes_cxcywh = out["pred_boxes"]  # (batch, nq, 4)
                pred_boxes_xyxy = box_ops.box_cxcywh_to_xyxy(pred_boxes_cxcywh)
                scale = torch.tensor([img_w, img_h, img_w, img_h], device=pred_boxes_xyxy.device)
                pred_boxes_xyxy = pred_boxes_xyxy * scale

                # 目标框
                target_xyxy = torch.tensor([x1, y1, x2, y2], dtype=torch.float32, device=device)

                # 提取最匹配的 query 特征
                feature = extract_query_features(model, out, pred_boxes_xyxy, target_xyxy)

                # 同时保存归一化的 ref_box (cxcywh) 用于注入时的初始锚框
                ref_box_cxcywh = tuple(float(v) for v in norm_box)

                # 存入数据库
                tm.save(
                    feature=feature,
                    defect_type=defect_type,
                    source_image=image_path,
                    box=(x1, y1, x2, y2),
                    ref_box=ref_box_cxcywh,
                )
                total_saved += 1
                print(f"  ✓ 框 ({x1},{y1},{x2},{y2}) → 特征已保存")

    tm.close()
    print(f"\n完成！共保存 {total_saved} 条模板到 {db_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="从标注图片提取 SAM3 模板特征")
    parser.add_argument("--annotations", default=r"E:\lora-scripts\sd-models\sam3_auto\annotations.json", help="标注 JSON 文件路径")
    parser.add_argument("--checkpoint", default="E:/code/sam/sam3/sam3.pt", help="SAM3 模型权重路径")
    parser.add_argument("--db", default="templates.db", help="模板数据库路径")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--bpe", default=None, help="BPE 词表路径")
    args = parser.parse_args()

    build_templates(args.annotations, args.checkpoint, args.db, args.device, args.bpe)
