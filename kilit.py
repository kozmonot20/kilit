import csv
from datetime import datetime, timezone
import math
import time
import cv2
import numpy as np

# --- KAMERA KALİBRASYON VE FİLTRE AYARLARI ---
BASE_HORIZONTAL_FOV = 65.0
BASE_VERTICAL_FOV = 40.0
MIN_TARGET_AREA = 120
MAX_TARGET_AREA = 15000
CONTRAST_THRESHOLD = 45
CONFIRM_FRAMES = 5
zoom_level = 1.0

# CSV Telemetri Dosyası
timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
log_filename = f"uap_otonom_log_{timestamp_str}.csv"
with open(log_filename, mode="w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Zaman_UTC",
        "Zoom",
        "X_Px",
        "Y_Px",
        "Azimuth_Deg",
        "Elevation_Deg",
        "Acisal_Hiz_Deg_Sn",
        "Kontrast_SNR",
    ])

cap = cv2.VideoCapture(0)
ret, first_frame = cap.read()
if not ret:
    print("HATA: Kamera açılamadı!")
    exit()

h, w = first_frame.shape[:2]
center_x, center_y = w // 2, h // 2

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
video_out = cv2.VideoWriter(
    f"uap_kanit_{timestamp_str}.mp4", fourcc, 20.0, (w, h)
)

bg_subtractor = cv2.createBackgroundSubtractorMOG2(
    history=500, varThreshold=100, detectShadows=False
)

prev_time = time.perf_counter()
prev_az, prev_el = 0.0, 0.0
mode = "WHOT"
track_streak = 0
last_pos = None

print("SİSTEM AKTİF:")
print("[1] Kapat | [2] Termal Mod | [3] Hassas | [4] Az Hassas | [5] Yakınlaştır | [6] Uzaklaştır")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (w, h))

    # --- DİJİTAL OPTİK ZOOM (5 ve 6 Tuşları) ---
    if zoom_level > 1.0:
        zw = int(w / zoom_level)
        zh = int(h / zoom_level)
        zx1 = (w - zw) // 2
        zy1 = (h - zh) // 2
        cropped = frame[zy1 : zy1 + zh, zx1 : zx1 + zw]
        frame = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)

    # Zoom'a göre gerçek anlık görüş açısı (FOV)
    curr_hfov = BASE_HORIZONTAL_FOV / zoom_level
    curr_vfov = BASE_VERTICAL_FOV / zoom_level

    curr_time = time.perf_counter()
    dt = curr_time - prev_time if (curr_time - prev_time) > 0 else 0.001

    # 1. Görüntü İyileştirme
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    bg_mean = float(np.mean(enhanced))

    # 2. Hareket Maskesi
    blurred = cv2.GaussianBlur(enhanced, (9, 9), 0)
    fg_mask = bg_subtractor.apply(blurred)
    _, thresh = cv2.threshold(fg_mask, 220, 255, cv2.THRESH_BINARY)
    thresh = cv2.erode(thresh, None, iterations=1)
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

    # 3. Akıllı Hedef Eleme
    valid_targets = []
    for c in contours:
        area = cv2.contourArea(c)
        if MIN_TARGET_AREA < area < MAX_TARGET_AREA:
            x, y, bw, bh = cv2.boundingRect(c)
            roi = enhanced[y : y + bh, x : x + bw]
            if roi.size > 0:
                snr = abs(float(np.mean(roi)) - bg_mean)
                if snr >= CONTRAST_THRESHOLD:
                    valid_targets.append((c, snr))

    if valid_targets:
        target, snr_diff = max(valid_targets, key=lambda item: item[1])
        x, y, bw, bh = cv2.boundingRect(target)
        obj_x = x + bw // 2
        obj_y = y + bh // 2

        if last_pos is not None:
            dist = math.hypot(obj_x - last_pos[0], obj_y - last_pos[1])
            if dist < 120:
                track_streak += 1
            else:
                track_streak = 1
        else:
            track_streak = 1

        last_pos = (obj_x, obj_y)

        if track_streak < CONFIRM_FRAMES:
            cv2.rectangle(hud, (x - 5, y - 5), (x + bw + 5, y + bh + 5), (0, 255, 255), 1)
            cv2.putText(
                hud,
                f"ANALYZING ({track_streak}/{CONFIRM_FRAMES})",
                (x - 5, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
                1,
            )
        else:
            # DOĞRULANMIŞ HEDEF: TAM KİLİTLENME
            az_offset = ((obj_x - center_x) / (w / 2)) * (curr_hfov / 2)
            el_offset = ((center_y - obj_y) / (h / 2)) * (curr_vfov / 2)

            if track_streak > CONFIRM_FRAMES:
                d_az = az_offset - prev_az
                d_el = el_offset - prev_el
                angular_velocity = math.sqrt(d_az**2 + d_el**2) / dt
            else:
                angular_velocity = 0.0

            prev_az, prev_el = az_offset, el_offset

            cv2.rectangle(hud, (x - 8, y - 8), (x + bw + 8, y + bh + 8), (0, 255, 0), 2)
            cv2.line(hud, (center_x, center_y), (obj_x, obj_y), (0, 255, 0), 1)

            cv2.putText(
                hud,
                "TARGET LOCKED [REC]",
                (x - 8, y - 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                hud,
                f"AZIMUTH: {az_offset:+.2f} DEG",
                (20, h - 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                hud_color,
                1,
            )
            cv2.putText(
                hud,
                f"ELEVATION: {el_offset:+.2f} DEG",
                (20, h - 62),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                hud_color,
                1,
            )
            cv2.putText(
                hud,
                f"ANG VELOCITY: {angular_velocity:.2f} DEG/S",
                (20, h - 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                hud,
                f"SNR: {snr_diff:.1f} | THR: {CONTRAST_THRESHOLD}",
                (w - 230, h - 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                hud_color,
                1,
            )

            utc_now = datetime.now(timezone.utc)
            with open(log_filename, mode="a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    utc_now.isoformat(),
                    round(zoom_level, 1),
                    obj_x,
                    obj_y,
                    round(az_offset, 3),
                    round(el_offset, 3),
                    round(angular_velocity, 3),
                    round(snr_diff, 2),
                ])

            if video_out.isOpened():
                video_out.write(hud)
    else:
        track_streak = 0
        last_pos = None
        cv2.putText(
            hud,
            f"SCANNING... | THR: {CONTRAST_THRESHOLD}",
            (20, h - 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 200, 255),
            1,
        )

    # Alt Tuş Rehberi Çubuğu
    cv2.putText(
        hud,
        "[1]Kapat [2]Termal [3]Hassas+ [4]Hassas- [5]Zoom+ [6]Zoom-",
        (20, h - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (160, 200, 160),
        1,
    )

    # Üst Bilgi Paneli
    fps = 1.0 / dt
    prev_time = curr_time
    utc_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    cv2.putText(
        hud,
        f"FLIR RADAR // {mode} // ZOOM: {zoom_level:.1f}x",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        hud_color,
        2,
    )
    cv2.putText(
        hud,
        f"FPS: {fps:.1f} | FOV: {curr_hfov:.1f}x{curr_vfov:.1f}",
        (w - 220, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        hud_color,
        1,
    )
    cv2.putText(
        hud,
        utc_str,
        (20, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        hud_color,
        1,
    )

    cv2.imshow("OTONOM UAP GOZLEM SISTEMI", hud)

    # --- 1-2-3-4-5-6 TUŞ KONTROLLERİ ---
    key = cv2.waitKey(1) & 0xFF
    if key == ord("1"):
        break
    elif key == ord("2"):
        mode = "BHOT" if mode == "WHOT" else "WHOT"
    elif key == ord("3"):
        CONTRAST_THRESHOLD = max(10, CONTRAST_THRESHOLD - 5)
    elif key == ord("4"):
        CONTRAST_THRESHOLD = min(150, CONTRAST_THRESHOLD + 5)
    elif key == ord("5"):
        zoom_level = min(5.0, round(zoom_level + 0.5, 1))
    elif key == ord("6"):
        zoom_level = max(1.0, round(zoom_level - 0.5, 1))

cap.release()
video_out.release()
cv2.destroyAllWindows()
print("Sistem kapatıldı. Kayıtlar masaüstüne işlendi.")
