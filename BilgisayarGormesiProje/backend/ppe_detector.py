from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
from ultralytics import YOLO


@dataclass
class PPEConfig:
    # Model dosyası
    model_path: Path = Path("models/best.pt")

    helmet_name: str = "helmet"
    vest_name: str = "security-vest"

    # Karar eşikleri
    present_threshold: float = 0.30   # bunun üstü "VAR"
    suspect_threshold: float = 0.05   # bunun üstü "ŞÜPHELİ"

    infer_conf: float = 0.05         
    infer_iou: float = 0.45
    infer_imgsz: int = 1280


class PPEDetector:


    def __init__(self, config: Optional[PPEConfig] = None):
        self.cfg = config or PPEConfig()

        if not self.cfg.model_path.exists():
            raise FileNotFoundError(f"Model bulunamadı: {self.cfg.model_path.resolve()}")

        self.model = YOLO(str(self.cfg.model_path))

    def analyze(self, image_rgb: np.ndarray) -> Dict:
      
        results = self.model.predict(
            image_rgb,
            conf=float(self.cfg.infer_conf),
            iou=float(self.cfg.infer_iou),
            imgsz=int(self.cfg.infer_imgsz),
            verbose=False,
        )

        r0 = results[0]
        names = r0.names

        best_conf = {
            self.cfg.helmet_name: 0.0,
            self.cfg.vest_name: 0.0,
        }

        if r0.boxes is not None and len(r0.boxes) > 0:
            for cls_id, conf in zip(r0.boxes.cls.tolist(), r0.boxes.conf.tolist()):
                cname = names[int(cls_id)]
                if cname in best_conf and float(conf) > best_conf[cname]:
                    best_conf[cname] = float(conf)

        helmet_conf = best_conf[self.cfg.helmet_name]
        vest_conf = best_conf[self.cfg.vest_name]

        helmet_status = self.decision(helmet_conf)
        vest_status = self.decision(vest_conf)

        warning = self.warning_text(helmet_conf, vest_conf)

        # Ultralytics plot() BGR döndürür
        annotated_bgr = r0.plot() if (r0.boxes is not None and len(r0.boxes) > 0) else None

        return {
            "helmet_conf": helmet_conf,
            "vest_conf": vest_conf,
            "helmet_status": helmet_status,
            "vest_status": vest_status,
            "warning": warning,
            "annotated_bgr": annotated_bgr,  # None olabilir
        }

    def decision(self, conf: float) -> str:
        if conf >= self.cfg.present_threshold:
            return "VAR"
        if conf >= self.cfg.suspect_threshold:
            return "ŞÜPHELİ"
        return "YOK"

    def warning_text(self, helmet_conf: float, vest_conf: float) -> str:
        missing = []
        if helmet_conf < self.cfg.present_threshold:
            missing.append("baret")
        if vest_conf < self.cfg.present_threshold:
            missing.append("yelek")

        if not missing:
            return "✅ Güvenlik kontrolü: Baret ve yelek TAKILI görünüyor."

        if len(missing) == 2:
            return "🚨 UYARI: Baret ve yelek TAKILMALI! (eksik görünüyor)"
        if missing[0] == "baret":
            return "🚨 UYARI: Baret TAKILMALI! (eksik görünüyor)"
        return "🚨 UYARI: Yelek TAKILMALI! (eksik görünüyor)"
