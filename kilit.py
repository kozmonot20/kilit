import csv
from datetime import datetime
import math
import time
import cv2
import numpy as np

# --- KAMERA KALİBRASYON AYARLARI ---
HORIZONTAL_FOV = 65.0
VERTICAL_FOV = 40.0
MIN_TARGET_AREA = 150  # Gürültüyü (sinek/piksel hatası) elemek için minimum piksel alanı

# CSV Telemetri Dosyası
timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
log_filename = f"uap_otonom_log_{timestamp_str}.csv"
with open(log_filename, mode="w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Zaman_UTC",
        "X_Px",
        "Y_Px",
        "Azimuth_Deg",
        "Elevation_Deg",
        "Acisal_Hiz_Deg_Sn",
        "Kontrast_SNR",
    ])

cap = cv2.VideoCapture(0)
ret, first_frame = cap.read()
h, w, _ = first_frame.shape
center_x, center_y = w // 2, h // 2

# Otomatik Video Kaydedici (Sadece kilitlenme anında kayıt yapar)
fourcc = cv2.VideoWriter_fourcc(*"XVID")
video_out = cv2.VideoWriter(
    f"uap_kanit_{timestamp_str}.avi", fourcc, 20.0, (w, h)
)

# Arka Plan Ayrıştırıcı (Hareketli cisimleri otonom yakalar)
bg_subtractor = cv2.createBackgroundSubtractorMOG2(
    history=300, varThreshold=40, detectShadows=False
)

prev_time = time.perf_counter()
prev_az, prev_el = 0.0, 0.0
mode = "WHOT"
lock_frames = 0

print("OTONOM GÖZLEM SİSTEMİ AKTİF. Kamerayı gökyüzüne doğrultun...")
print("Çıkış için 'Q', Termal Mod değişimi için 'M' tuşuna basın.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    curr_time = time.perf_counter()
    dt = curr_time - prev_time if (curr_time - prev_time) > 0 else 0.001

    # 1. Görüntü İyileştirme (FLIR Termal Kontrast)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # 2. Otonom Hareket ve Hedef Tespiti
    blurred = cv2.GaussianBlur(enhanced, (7, 7), 0)
    fg_mask = bg_subtractor.apply(blurred)
    _, thresh = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
    thresh = cv2.dilate(thresh, None, iterations=2)

    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    display_img = (
        cv2.bitwise_not(enhanced) if mode == "BHOT" else enhanced.copy()
    )
    hud = cv2.cvtColor(display_img, cv2.COLOR_GRAY2BGR)
    hud_color = (220, 255, 220)

    # Merkez Nişangah
    cv2.line(hud, (center_x - 35, center_y), (center_x - 10, center_y), hud_color, 1)
    cv2.line(hud, (center_x + 10, center_y), (center_x + 35, center_y), hud_color, 1)
    cv2.line(hud, (center_x, center_y - 35), (center_x, center_y - 10), hud_color, 1)
    cv2.line(hud, (center_x, center_y + 10), (center_x, center_y + 35), hud_color, 1)

    # En belirgin hedefi seç
    valid_targets = [
        c for c in contours if cv2.contourArea(c) > MIN_TARGET_AREA
    ]

    if valid_targets:
        # En büyük/belirgin anomaliye otonom kilitlen
        target = max(valid_targets, key=cv2.contourArea)
        x, y, bw, bh = cv2.boundingRect(target)
        obj_x = x + bw // 2
        obj_y = y + bh // 2
        lock_frames += 1

        # Gerçek Kinematik Hesaplamalar
        az_offset = ((obj_x - center_x) / (w / 2)) * (HORIZONTAL_FOV / 2)
        el_offset = ((center_y - obj_y) / (h / 2)) * (VERTICAL_FOV / 2)

        if lock_frames > 1:
            d_az = az_offset - prev_az
            d_el = el_offset - prev_el
            angular_velocity = math.sqrt(d_az**2 + d_el**2) / dt
        else:
            angular_velocity = 0.0

        prev_az, prev_el = az_offset, el_offset

        # Kontrast / Sinyal Farkı
        roi = enhanced[y : y + bh, x : x + bw]
        snr_diff = (
            abs(float(np.mean(roi)) - float(np.mean(enhanced)))
            if roi.size > 0
            else 0.0
        )

        # FLIR Kilitlenme Çizimleri
        cv2.rectangle(hud, (x - 8, y - 8), (x + bw + 8, y + bh + 8), (0, 255, 0), 2)
        cv2.line(hud, (center_x, center_y), (obj_x, obj_y), (0, 255, 0), 1)

        cv2.putText(
            hud,
            "AUTO-LOCKED [REC]",
            (x - 8, y - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            hud,
            f"AZIMUTH: {az_offset:+.2f} DEG",
            (20, h - 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            hud_color,
            1,
        )
        cv2.putText(
            hud,
            f"ELEVATION: {el_offset:+.2f} DEG",
            (20, h - 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            hud_color,
            1,
        )
        cv2.putText(
            hud,
            f"ANG VELOCITY: {angular_velocity:.2f} DEG/S",
            (20, h - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            hud,
            f"SNR DELTA: {snr_diff:.1f}",
            (w - 220, h - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            hud_color,
            1,
        )

        # Telemetriyi CSV'ye ve Görüntüyü Videoya Kaydet
        with open(log_filename, mode="a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.utcnow().isoformat(),
                obj_x,
                obj_y,
                round(az_offset, 3),
                round(el_offset, 3),
                round(angular_velocity, 3),
                round(snr_diff, 2),
            ])

        video_out.write(hud)
    else:
        lock_frames = 0
        cv2.putText(
            hud,
            "SCANNING SKY...",
            (20, h - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 200, 255),
            1,
        )

    # Üst Bilgi Paneli
    fps = 1.0 / dt
    prev_time = curr_time
    cv2.putText(
        hud,
        f"FLIR AUTONOMOUS // {mode}",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        hud_color,
        2,
    )
    cv2.putText(
        hud,
        f"FPS: {fps:.1f}",
        (w - 130, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        hud_color,
        1,
    )
    cv2.putText(
        hud,
        datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC"),
        (20, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        hud_color,
        1,
    )

    cv2.imshow("OTONOM UAP GOZLEM SISTEMI", hud)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("m"):
        mode = "BHOT" if mode == "WHOT" else "WHOT"
    elif key == ord("q"):
        break

cap.release()
video_out.release()
cv2.destroyAllWindows()
print(f"Oturum kapandı. Video ve CSV telemetri dosyaları kaydedildi.")
