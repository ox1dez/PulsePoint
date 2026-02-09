import os
from pathlib import Path
import csv

import cv2
import mediapipe as mp
import numpy as np


ROOT_DIR = Path("img_dataset/test") 
EMOTIONS = ["angry", "happy", "neutral", "sad"]

IDX = {
    # рот
    "upper_lip_mid": 13,
    "lower_lip_mid": 14,
    "mouth_left": 61,
    "mouth_right": 291,

    # Брови (внутренние)
    "brow_inner_right": 70,
    "brow_inner_left": 336,

    # Глаза
    "right_eye_outer": 33,
    "right_eye_inner": 133,
    "right_eye_upper": 159,
    "right_eye_lower": 145,

    "left_eye_outer": 263,
    "left_eye_inner": 362,
    "left_eye_upper": 386,
    "left_eye_lower": 374,
}


def dist(p1, p2) -> float:
    p1 = np.asarray(p1, dtype=np.float32)
    p2 = np.asarray(p2, dtype=np.float32)
    return float(np.linalg.norm(p1 - p2))


def get_xy(landmarks, idx: int):
    lm = landmarks[idx]
    return (lm.x, lm.y)


def extract_features(face_landmarks):
    lm = face_landmarks.landmark

    upper_lip_mid = get_xy(lm, IDX["upper_lip_mid"])
    lower_lip_mid = get_xy(lm, IDX["lower_lip_mid"])
    mouth_left = get_xy(lm, IDX["mouth_left"])
    mouth_right = get_xy(lm, IDX["mouth_right"])

    mouth_width = dist(mouth_left, mouth_right)
    mouth_open_raw = dist(upper_lip_mid, lower_lip_mid)

    # открытость рта
    mouth_open = (mouth_open_raw / mouth_width) if mouth_width > 1e-6 else np.nan

    mouth_center_y = (upper_lip_mid[1] + lower_lip_mid[1]) / 2.0
    y_left_corner = mouth_left[1]
    y_right_corner = mouth_right[1]

    # улыбка (если вверх (радостный) то один знак, вниз - другой)
    smile_num = (mouth_center_y - y_left_corner) + (mouth_center_y - y_right_corner)
    smile = (smile_num / mouth_width) if mouth_width > 1e-6 else np.nan

    # брови
    brow_inner_right = get_xy(lm, IDX["brow_inner_right"])
    brow_inner_left = get_xy(lm, IDX["brow_inner_left"])

    eye_outer_left = get_xy(lm, IDX["right_eye_outer"])
    eye_outer_right = get_xy(lm, IDX["left_eye_outer"])
    inter_outer_eye = dist(eye_outer_left, eye_outer_right)

    brow_distance_raw = dist(brow_inner_left, brow_inner_right)
    brow_distance = (brow_distance_raw / inter_outer_eye) if inter_outer_eye > 1e-6 else np.nan

    # brow_eye_gap = avg( y_brow_inner - y_eye_upper )
    right_eye_upper = get_xy(lm, IDX["right_eye_upper"])
    left_eye_upper = get_xy(lm, IDX["left_eye_upper"])

    brow_eye_gap = (
        (brow_inner_right[1] - right_eye_upper[1]) +
        (brow_inner_left[1] - left_eye_upper[1])
    ) / 2.0

    # открытость глаз
    right_eye_inner = get_xy(lm, IDX["right_eye_inner"])
    left_eye_inner = get_xy(lm, IDX["left_eye_inner"])

    right_eye_lower = get_xy(lm, IDX["right_eye_lower"])
    left_eye_lower = get_xy(lm, IDX["left_eye_lower"])

    right_eye_open = dist(right_eye_upper, right_eye_lower) / max(dist(eye_outer_left, right_eye_inner), 1e-6)
    left_eye_open = dist(left_eye_upper, left_eye_lower) / max(dist(eye_outer_right, left_eye_inner), 1e-6)

    eye_open = (right_eye_open + left_eye_open) / 2.0

    return {
        "mouth_open": mouth_open,
        "smile": smile,
        "brow_distance": brow_distance,
        "brow_eye_gap": brow_eye_gap,
        "eye_open": eye_open,
    }


def main():
    mp_face_mesh = mp.solutions.face_mesh

    with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5
    ) as face_mesh:

        for emotion in EMOTIONS:
            in_dir = ROOT_DIR / emotion
            if not in_dir.exists():
                print(f"[WARN] папка не найдена: {in_dir}")
                continue

            out_csv = ROOT_DIR / f"{emotion}_features.csv"
            rows = []

            img_paths = sorted([p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]])

            print(f"[INFO] {emotion}: найдено {len(img_paths)} изображений")

            for img_path in img_paths:
                img_bgr = cv2.imread(str(img_path))
                if img_bgr is None:
                    print(f"[WARN] не смог прочитать: {img_path}")
                    continue

                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                results = face_mesh.process(img_rgb)

                if not results.multi_face_landmarks:
                    # если лица нет - пропустить или записать NaN
                    rows.append({
                        "image": img_path.name,
                        "mouth_open": np.nan,
                        "smile": np.nan,
                        "brow_distance": np.nan,
                        "brow_eye_gap": np.nan,
                        "eye_open": np.nan,
                        "has_face": 0
                    })
                    continue

                feats = extract_features(results.multi_face_landmarks[0])
                feats["image"] = img_path.name
                feats["has_face"] = 1
                rows.append(feats)

            # CSV
            fieldnames = ["image", "mouth_open", "smile", "brow_distance", "brow_eye_gap", "eye_open", "has_face"]
            with open(out_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)

            print(f"[OK] сохранено: {out_csv} (строк: {len(rows)})")


if __name__ == "__main__":
    main()
