"""
模板特征管理器 — SQLite 后端
存储/加载 SAM3 Decoder 输出的 query 特征向量
"""
import sqlite3
import numpy as np
import torch
from pathlib import Path
from typing import List, Optional, Tuple


class TemplateManager:
    def __init__(self, db_path: str = "templates.db"):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self._create_table()

    def _create_table(self):
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS templates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                defect_type TEXT NOT NULL,
                feature BLOB NOT NULL,
                source_image TEXT,
                box_x1 REAL, box_y1 REAL, box_x2 REAL, box_y2 REAL,
                ref_cx REAL, ref_cy REAL, ref_w REAL, ref_h REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        # 向旧库平滑迁移：补充 ref_box 字段
        cols = {row[1] for row in self.conn.execute("PRAGMA table_info(templates)").fetchall()}
        if "ref_cx" not in cols:
            self.conn.execute("ALTER TABLE templates ADD COLUMN ref_cx REAL")
        if "ref_cy" not in cols:
            self.conn.execute("ALTER TABLE templates ADD COLUMN ref_cy REAL")
        if "ref_w" not in cols:
            self.conn.execute("ALTER TABLE templates ADD COLUMN ref_w REAL")
        if "ref_h" not in cols:
            self.conn.execute("ALTER TABLE templates ADD COLUMN ref_h REAL")
        self.conn.commit()

    def save(self, feature: torch.Tensor, defect_type: str,
             source_image: str = "", box: Tuple[float, float, float, float] = (0, 0, 0, 0),
             ref_box: Tuple[float, float, float, float] = (0.5, 0.5, 0.3, 0.3)):
        """保存一条模板特征"""
        feat_np = feature.detach().cpu().float().numpy()
        blob = feat_np.tobytes()
        self.conn.execute(
            "INSERT INTO templates (defect_type, feature, source_image, box_x1, box_y1, box_x2, box_y2, ref_cx, ref_cy, ref_w, ref_h) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (defect_type, blob, source_image, *box, *ref_box)
        )
        self.conn.commit()

    def load(self, defect_type: Optional[str] = None, device: str = "cpu") -> List[dict]:
        """加载模板特征，返回 [{feature: Tensor(256,), defect_type, source_image, box, ref_box}]"""
        if defect_type:
            rows = self.conn.execute(
                "SELECT feature, defect_type, source_image, box_x1, box_y1, box_x2, box_y2, ref_cx, ref_cy, ref_w, ref_h FROM templates WHERE defect_type=?",
                (defect_type,)
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT feature, defect_type, source_image, box_x1, box_y1, box_x2, box_y2, ref_cx, ref_cy, ref_w, ref_h FROM templates"
            ).fetchall()

        results = []
        for blob, dt, src, x1, y1, x2, y2, ref_cx, ref_cy, ref_w, ref_h in rows:
            feat = torch.from_numpy(np.frombuffer(blob, dtype=np.float32).copy()).to(device)
            if None in (ref_cx, ref_cy, ref_w, ref_h):
                ref_box = (0.5, 0.5, 0.3, 0.3)
            else:
                ref_box = (ref_cx, ref_cy, ref_w, ref_h)
            results.append({
                "feature": feat,
                "defect_type": dt,
                "source_image": src,
                "box": (x1, y1, x2, y2),
                "ref_box": ref_box,
            })
        return results

    def load_features_tensor(self, defect_type: Optional[str] = None, device: str = "cpu") -> torch.Tensor:
        """加载所有模板特征，返回 (N, 256) Tensor"""
        templates = self.load(defect_type, device)
        if not templates:
            return torch.zeros(0, 256, device=device)
        return torch.stack([t["feature"] for t in templates])

    def count(self, defect_type: Optional[str] = None) -> int:
        if defect_type:
            return self.conn.execute("SELECT COUNT(*) FROM templates WHERE defect_type=?", (defect_type,)).fetchone()[0]
        return self.conn.execute("SELECT COUNT(*) FROM templates").fetchone()[0]

    def clear(self, defect_type: Optional[str] = None):
        if defect_type:
            self.conn.execute("DELETE FROM templates WHERE defect_type=?", (defect_type,))
        else:
            self.conn.execute("DELETE FROM templates")
        self.conn.commit()

    def close(self):
        self.conn.close()
