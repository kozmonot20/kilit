import csv
from datetime import datetime, timezone
import math
import time
import cv2
import numpy as np

# --- KAMERA SEÇİCİ ---
print("Aktif kameralar taranıyor...")
available_cams = []
for idx in range(4):
    test_cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    if test_cap.isOpened():
        ret, _ = test_cap.read()
        if ret:
            available_cams.append(idx)
        test_cap.release()

if not available_cams:
    print("HATA: Hiçbir kamera bulunamadı!")
    exit()

print(f"Bulunan kameralar: {available_cams}")
if len(available_cams) > 1:
    cam_id = int(input(f"Kullanmak istediğin kamera numarasını yaz {available_cams}: "))
else:
    cam_id = available_cams[0]
    print(f"Tek kamera bulundu, {cam_id} numaralı kamera seçildi.")

# --- KAMERA KALİBRASYON VE FİLTRE AYARLARI ---
BASE_HORIZONTAL_FOV = 65.0
BASE_VERTICAL_FOV = 40.0
MIN_TARGET_AREA = 50
MAX_TARGET_AREA = 15000
CONTRAST_THRESHOLD = 40
CONFIRM_FRAMES = 4
zoom_level = 1.0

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

cap = cv2.VideoCapture(cam_id, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

ret, first_frame = cap.read()
if not ret:
    print("HATA: Seçilen kamera açılamadı!")
    exit()

h, w = first_frame.shape[:2]
center_x, center_y = w // 2, h // 2

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
video_out = cv2.VideoWriter(
    f"uap_kanit_{timestamp_str}.mp4", fourcc, 25.0, (w, h)
)

bg_subtractor = cv2.createBackgroundSubtractorMOG2(
    history=400, varThreshold=90, detectShadows=False
)

acc_frame = first_frame.copy()
prev_time = time.perf_counter()
prev_az, prev_el = 0.0, 0.0
mode = "WHOT"
track_streak = 0
last_pos = None
pan_x, pan_y = center_x, center_y

clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))

print(f"FLIR1 ATFLIR RADARI AKTİF (Kamera {cam_id} - {w}x{h}):")
print("1: Kapat | 2: Termal | 3: Hassas+ | 4: Hassas- | 5: Net Zoom+ (20x) | 6: Zoom-")

while True:
    ret, raw_frame = cap.read()
    if not ret:
        break

    cv2.addWeighted(raw_frame, 0.65, acc_frame, 0.35, 0, acc_frame)

    small_gray = cv2.cvtColor(
        cv2.resize(acc_frame, (w // 2, h // 2)), cv2.COLOR_BGR2GRAY
    )
    bg_mean = float(np.mean(small_gray))

    blurred = cv2.GaussianBlur(small_gray, (7, 7), 0)
    fg_mask = bg_subtractor.apply(blurred)
    _, thresh = cv2.threshold(fg_mask, 220, 255, cv2.THRESH_BINARY)
    thresh = cv2.dilate(thresh, None, iterations=2)

    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    valid_targets = []
    for c in contours:
        area = cv2.contourArea(c) * 4
        if MIN_TARGET_AREA < area < MAX_TARGET_AREA:
            sx, sy, sbw, sbh = cv2.boundingRect(c)
            roi = small_gray[sy : sy + sbh, sx : sx + sbw]
            if roi.size > 0:
                snr = abs(float(np.mean(roi)) - bg_mean)
                if snr >= CONTRAST_THRESHOLD:
                    valid_targets.append(((sx * 2, sy * 2, sbw * 2, sbh * 2), snr))

    target_locked = False
    target_box = None
    snr_diff = 0.0

    if valid_targets:
        (x, y, bw, bh), snr_diff = max(valid_targets, key=lambda item: item[1])
        obj_x = x + bw // 2
        obj_y = y + bh // 2

        if last_pos is not None:
            dist = math.hypot(obj_x - last_pos[0], obj_y - last_pos[1])
            track_streak = track_streak + 1 if dist < 160 else 1
        else:
            track_streak = 1

        last_pos = (obj_x, obj_y)

        if track_streak >= CONFIRM_FRAMES:
            target_locked = True
            target_box = (x, y, bw, bh, obj_x, obj_y)
            pan_x = int(0.8 * pan_x + 0.2 * obj_x)
            pan_y = int(0.8 * pan_y + 0.2 * obj_y)
        else:
            pan_x = int(0.9 * pan_x + 0.1 * center_x)
            pan_y = int(0.9 * pan_y + 0.1 * center_y)
    else:
        track_streak = 0
        last_pos = None
        pan_x = int(0.9 * pan_x + 0.1 * center_x)
        pan_y = int(0.9 * pan_y + 0.1 * center_y)
    if zoom_level > 1.0:
        zw = max(32, int(w / zoom_level))
        zh = max(32, int(h / zoom_level))

        zx1 = max(0, min(w - zw, pan_x - zw // 2))
        zy1 = max(0, min(h - zh, pan_y - zh // 2))

        cropped = acc_frame[zy1 : zy1 + zh, zx1 : zx1 + zw]
        zoomed_frame = cv2.resize(
            cropped, (w, h), interpolation=cv2.INTER_LANCZOS4
        )

        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        zoomed_frame = cv2.filter2D(zoomed_frame, -1, kernel)
    else:
        zx1, zy1, zw, zh = 0, 0, w, h
        zoomed_frame = acc_frame

    gray_zoomed = cv2.cvtColor(zoomed_frame, cv2.COLOR_BGR2GRAY)
    enhanced_zoomed = clahe.apply(gray_zoomed)

    display_img = (
        cv2.bitwise_not(enhanced_zoomed)
        if mode == "BHOT"
        else enhanced_zoomed
    )
    hud = cv2.cvtColor(display_img, cv2.COLOR_GRAY2BGR)
    hud_color = (220, 255, 220)

    # FLIR1 Merkez Nişangahı (Kesik Artı)
    cv2.line(hud, (center_x - 45, center_y), (center_x - 15, center_y), hud_color, 1)
    cv2.line(hud, (center_x + 15, center_y), (center_x + 45, center_y), hud_color, 1)
    cv2.line(hud, (center_x, center_y - 45), (center_x, center_y - 15), hud_color, 1)
    cv2.line(hud, (center_x, center_y + 15), (center_x, center_y + 45), hud_color, 1)

    curr_time = time.perf_counter()
    dt = curr_time - prev_time if (curr_time - prev_time) > 0 else 0.001
    curr_hfov = BASE_HORIZONTAL_FOV / zoom_level
    curr_vfov = BASE_VERTICAL_FOV / zoom_level

    if target_locked and target_box is not None:
        x, y, bw, bh, obj_x, obj_y = target_box

        scale_x = w / zw
        scale_y = h / zh
        zx = int((x - zx1) * scale_x)
        zy = int((y - zy1) * scale_y)
        zbw = int(bw * scale_x)
        zbh = int(bh * scale_y)
        z_obj_x = zx + zbw // 2
        z_obj_y = zy + zbh // 2

        az_offset = ((obj_x - center_x) / (w / 2)) * (BASE_HORIZONTAL_FOV / 2)
        el_offset = ((center_y - obj_y) / (h / 2)) * (BASE_VERTICAL_FOV / 2)

        if track_streak > CONFIRM_FRAMES:
            d_az = az_offset - prev_az
            d_el = el_offset - prev_el
            angular_velocity = math.sqrt(d_az**2 + d_el**2) / dt
        else:
            angular_velocity = 0.0

        prev_az, prev_el = az_offset, el_offset

        # --- ORİJİNAL FLIR1 İKİ YAN ÇUBUKLU KİLİTLENME NİŞANGAHI ---
        bar_offset = max(25, zbw // 2 + 18)   # Cismin sağ ve sol yanındaki mesafe
        bar_half_h = max(22, zbh // 2 + 12)   # Çubukların dikey uzunluğu
        tick_len = 8                          # Çubuk uçlarındaki içe dönük tırnaklar

        left_x = z_obj_x - bar_offset
        right_x = z_obj_x + bar_offset
        top_y = z_obj_y - bar_half_h
        bot_y = z_obj_y + bar_half_h

        # Sol Dikey Çubuk ve FLIR tırnakları
        cv2.line(hud, (left_x, top_y), (left_x, bot_y), hud_color, 2)
        cv2.line(hud, (left_x, top_y), (left_x + tick_len, top_y), hud_color, 2)
        cv2.line(hud, (left_x, bot_y), (left_x + tick_len, bot_y), hud_color, 2)

        # Sağ Dikey Çubuk ve FLIR tırnakları
        cv2.line(hud, (right_x, top_y), (right_x, bot_y), hud_color, 2)
        cv2.line(hud, (right_x, top_y), (right_x - tick_len, top_y), hud_color, 2)
        cv2.line(hud, (right_x, bot_y), (right_x - tick_len, bot_y), hud_color, 2)

        cv2.putText(
            hud,
            "TRACKING [REC]",
            (left_x, max(20, top_y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            hud_color,
            1,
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
    elif valid_targets and track_streak < CONFIRM_FRAMES:
        cv2.putText(
            hud,
            f"ACQUIRING TARGET ({track_streak}/{CONFIRM_FRAMES})...",
            (20, h - 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
        )
    else:
        cv2.putText(
            hud,
            f"SCANNING... | THR: {CONTRAST_THRESHOLD}",
            (20, h - 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 200, 255),
            1,
        )

    cv2.putText(
        hud,
        "1:Kapat  2:Termal  3:Hassas+  4:Hassas-  5:Net Zoom+ (20x)  6:Zoom-",
        (20, h - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (160, 200, 160),
        1,
    )

    fps = 1.0 / dt
    prev_time = curr_time
    utc_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    cv2.putText(
        hud,
        f"ATFLIR // {mode} // {zoom_level:.1f}x NAR",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        hud_color,
        2,
    )
    cv2.putText(
        hud,
        f"FPS: {fps:.1f} | FOV: {curr_hfov:.2f}x{curr_vfov:.2f}",
        (w - 230, 30),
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
        step = 0.5 if zoom_level < 5.0 else 1.0
        zoom_level = min(20.0, round(zoom_level + step, 1))
    elif key == ord("6"):
        step = 0.5 if zoom_level <= 5.0 else 1.0
        zoom_level = max(1.0, round(zoom_level - step, 1))

cap.release()
video_out.release()
cv2.destroyAllWindows()
print("Sistem kapatıldı. Kayıtlar masaüstüne işlendi.")
