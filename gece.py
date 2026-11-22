from collections import deque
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

# --- KALİBRASYON VE SİSTEM AYARLARI ---
BASE_HORIZONTAL_FOV = 65.0
BASE_VERTICAL_FOV = 40.0
MIN_TARGET_AREA = 45
MAX_TARGET_AREA = 18000
CONTRAST_THRESHOLD = 38
CONFIRM_FRAMES = 4
LOCK_GATE_RADIUS = 95
zoom_level = 1.0
night_gain = 1.5
light_accum_frames = 4  # Karanlıkta ışık toplama kare sayısı (1-8 arası)

modes = ["WHOT", "BHOT", "FLIR-GRN", "IRONBOW", "STARLIGHT-NV", "ULTRA-NVG"]
mode_idx = 5  # Doğrudan ULTRA-NVG modunda başlar

gamma = 0.45
inv_gamma = 1.0 / gamma
gamma_table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")

timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
log_filename = f"uap_telemetri_pro_{timestamp_str}.csv"
with open(log_filename, mode="w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Zaman_UTC", "Mod", "Zoom", "Gain", "X_Px", "Y_Px",
        "Azimuth_Deg", "Elevation_Deg", "Acisal_Hiz_Deg_Sn",
        "Acisal_Ivme_Deg_Sn2", "Kontrast_SNR",
    ])

cap = cv2.VideoCapture(cam_id, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

# Donanımsal düşük ışık pozlama ve kazanç zorlama
cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
cap.set(cv2.CAP_PROP_EXPOSURE, -2)
cap.set(cv2.CAP_PROP_GAIN, 255)

ret, first_frame = cap.read()
if not ret:
    print("HATA: Seçilen kamera açılamadı!")
    exit()

h, w = first_frame.shape[:2]
center_x, center_y = w // 2, h // 2

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
video_out = cv2.VideoWriter(f"uap_kanit_pro_{timestamp_str}.mp4", fourcc, 25.0, (w, h))

bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=400, varThreshold=90, detectShadows=False)
acc_frame = first_frame.copy()
light_buffer = deque(maxlen=light_accum_frames)
prev_gray_eis = cv2.cvtColor(cv2.resize(first_frame, (w // 4, h // 4)), cv2.COLOR_BGR2GRAY).astype(np.float32)

trail_points = deque(maxlen=25)
prev_time = time.perf_counter()
prev_az, prev_el = 0.0, 0.0
prev_vel = 0.0
track_streak = 0
last_pos = None
is_sticky_locked = False
lost_frames = 0
pan_x, pan_y = center_x, center_y

clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))

print("ATFLIR ULTRA-PRO [ULTRA-NVG] AKTİF")
print("1:Kapat | 2:Mod | 3:Hassas+ | 4:Hassas- | 5:Zoom+ | 6:Zoom- | 7:Gece+ | 8:Gece- | 9:Kilit Bırak | 0:Işık Topla+")
while True:
    ret, raw_frame = cap.read()
    if not ret:
        break

    curr_mode = modes[mode_idx]

    # 1. IŞIK TOPLAMA (LIGHT ACCUMULATION)
    if curr_mode in ["STARLIGHT-NV", "ULTRA-NVG"]:
        light_buffer.append(raw_frame.astype(np.float32))
        if len(light_buffer) > 1:
            stacked = np.mean(light_buffer, axis=0)
            raw_frame = np.clip(stacked, 0, 255).astype(np.uint8)

    # 2. YÜKSEK GECE KAZANCI VE GÜRÜLTÜ BASKILAMA
    if night_gain > 1.0:
        beta_boost = 18 if curr_mode == "ULTRA-NVG" else 10
        raw_frame = cv2.convertScaleAbs(raw_frame, alpha=night_gain, beta=beta_boost)
        if night_gain >= 2.5:
            raw_frame = cv2.medianBlur(raw_frame, 3)

    # 3. EIS (ELEKTRONİK GÖRÜNTÜ SABİTLEME)
    curr_gray_eis = cv2.cvtColor(cv2.resize(raw_frame, (w // 4, h // 4)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    (shift_x, shift_y), _ = cv2.phaseCorrelate(prev_gray_eis, curr_gray_eis)
    prev_gray_eis = curr_gray_eis

    if abs(shift_x) < 15 and abs(shift_y) < 15:
        M = np.float32([[1, 0, -shift_x * 4], [0, 1, -shift_y * 4]])
        raw_frame = cv2.warpAffine(raw_frame, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

    blend_alpha = 0.45 if zoom_level > 15.0 else 0.65
    cv2.addWeighted(raw_frame, blend_alpha, acc_frame, 1.0 - blend_alpha, 0, acc_frame)

    small_gray = cv2.cvtColor(cv2.resize(acc_frame, (w // 2, h // 2)), cv2.COLOR_BGR2GRAY)
    bg_mean = float(np.mean(small_gray))

    blurred = cv2.GaussianBlur(small_gray, (7, 7), 0)
    fg_mask = bg_subtractor.apply(blurred)
    _, thresh = cv2.threshold(fg_mask, 220, 255, cv2.THRESH_BINARY)
    thresh = cv2.dilate(thresh, None, iterations=2)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    valid_targets = []
    for c in contours:
        area = cv2.contourArea(c) * 4
        if MIN_TARGET_AREA < area < MAX_TARGET_AREA:
            sx, sy, sbw, sbh = cv2.boundingRect(c)
            roi = small_gray[sy : sy + sbh, sx : sx + sbw]
            if roi.size > 0:
                snr = abs(float(np.mean(roi)) - bg_mean)
                if snr >= CONTRAST_THRESHOLD:
                    fx, fy, fbw, fbh = sx * 2, sy * 2, sbw * 2, sbh * 2
                    cx, cy = fx + fbw // 2, fy + fbh // 2
                    valid_targets.append(((fx, fy, fbw, fbh, cx, cy), snr))

    target_locked = False
    target_box = None
    snr_diff = 0.0

    if is_sticky_locked and last_pos is not None:
        gated_targets = [
            t for t in valid_targets
            if math.hypot(t[0][4] - last_pos[0], t[0][5] - last_pos[1]) <= LOCK_GATE_RADIUS
        ]
        if gated_targets:
            best = min(gated_targets, key=lambda t: math.hypot(t[0][4] - last_pos[0], t[0][5] - last_pos[1]))
            target_box, snr_diff = best
            last_pos = (target_box[4], target_box[5])
            target_locked = True
            lost_frames = 0
            track_streak += 1
        else:
            lost_frames += 1
            if lost_frames > 12:
                is_sticky_locked = False
                track_streak = 0
                last_pos = None
                trail_points.clear()
    else:
        if valid_targets:
            best = max(valid_targets, key=lambda item: item[1])
            box_data, snr_diff = best
            obj_x, obj_y = box_data[4], box_data[5]

            if last_pos is not None:
                dist = math.hypot(obj_x - last_pos[0], obj_y - last_pos[1])
                track_streak = track_streak + 1 if dist < 120 else 1
            else:
                track_streak = 1

            last_pos = (obj_x, obj_y)

            if track_streak >= CONFIRM_FRAMES:
                is_sticky_locked = True
                target_locked = True
                target_box = box_data
                lost_frames = 0
        else:
            track_streak = 0
            last_pos = None
            trail_points.clear()

    if target_locked and target_box is not None:
        obj_x, obj_y = target_box[4], target_box[5]
        pan_speed = 0.35 if zoom_level >= 15.0 else 0.2
        pan_x = int((1.0 - pan_speed) * pan_x + pan_speed * obj_x)
        pan_y = int((1.0 - pan_speed) * pan_y + pan_speed * obj_y)
    elif not is_sticky_locked:
        pan_x = int(0.9 * pan_x + 0.1 * center_x)
        pan_y = int(0.9 * pan_y + 0.1 * center_y)
    if zoom_level > 1.0:
        zw = max(16, int(w / zoom_level))
        zh = max(10, int(h / zoom_level))
        zx1 = max(0, min(w - zw, pan_x - zw // 2))
        zy1 = max(0, min(h - zh, pan_y - zh // 2))

        cropped = acc_frame[zy1 : zy1 + zh, zx1 : zx1 + zw]
        zoomed_frame = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LANCZOS4)
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        zoomed_frame = cv2.filter2D(zoomed_frame, -1, kernel)
    else:
        zx1, zy1, zw, zh = 0, 0, w, h
        zoomed_frame = acc_frame

    gray_zoomed = cv2.cvtColor(zoomed_frame, cv2.COLOR_BGR2GRAY)
    enhanced_zoomed = clahe.apply(gray_zoomed)

    if curr_mode == "WHOT":
        hud = cv2.cvtColor(enhanced_zoomed, cv2.COLOR_GRAY2BGR)
        hud_color = (220, 255, 220)
    elif curr_mode == "BHOT":
        hud = cv2.cvtColor(cv2.bitwise_not(enhanced_zoomed), cv2.COLOR_GRAY2BGR)
        hud_color = (20, 40, 20)
    elif curr_mode == "FLIR-GRN":
        zeros = np.zeros_like(enhanced_zoomed)
        hud = cv2.merge([zeros, enhanced_zoomed, zeros])
        hud_color = (150, 255, 150)
    elif curr_mode == "IRONBOW":
        hud = cv2.applyColorMap(enhanced_zoomed, cv2.COLORMAP_INFERNO)
        hud_color = (255, 255, 255)
    elif curr_mode == "STARLIGHT-NV":
        starlight = cv2.LUT(enhanced_zoomed, gamma_table)
        b_ch = np.clip(starlight * 1.15, 0, 255).astype(np.uint8)
        g_ch = np.clip(starlight * 1.05, 0, 255).astype(np.uint8)
        r_ch = np.clip(starlight * 0.75, 0, 255).astype(np.uint8)
        hud = cv2.merge([b_ch, g_ch, r_ch])
        hud_color = (255, 240, 180)
    else:  # ULTRA-NVG
        nvg_boost = cv2.LUT(enhanced_zoomed, gamma_table)
        nvg_boost = cv2.normalize(nvg_boost, None, 0, 255, cv2.NORM_MINMAX)
        b_ch = np.clip(nvg_boost * 0.25, 0, 255).astype(np.uint8)
        g_ch = np.clip(nvg_boost * 1.25, 0, 255).astype(np.uint8)
        r_ch = np.clip(nvg_boost * 0.15, 0, 255).astype(np.uint8)
        hud = cv2.merge([b_ch, g_ch, r_ch])
        hud_color = (120, 255, 120)

    cv2.line(hud, (center_x - 50, center_y), (center_x - 15, center_y), hud_color, 1)
    cv2.line(hud, (center_x + 15, center_y), (center_x + 50, center_y), hud_color, 1)
    cv2.line(hud, (center_x, center_y - 50), (center_x, center_y - 15), hud_color, 1)
    cv2.line(hud, (center_x, center_y + 15), (center_x, center_y + 50), hud_color, 1)

    for offset in range(-200, 201, 40):
        tick_h = 10 if offset % 80 == 0 else 5
        cv2.line(hud, (center_x + offset, 70), (center_x + offset, 70 + tick_h), hud_color, 1)

    curr_time = time.perf_counter()
    dt = curr_time - prev_time if (curr_time - prev_time) > 0 else 0.001
    curr_hfov = BASE_HORIZONTAL_FOV / zoom_level
    curr_vfov = BASE_VERTICAL_FOV / zoom_level

    if target_locked and target_box is not None:
        x, y, bw, bh, obj_x, obj_y = target_box
        scale_x, scale_y = w / zw, h / zh
        zx, zy = int((x - zx1) * scale_x), int((y - zy1) * scale_y)
        zbw, zbh = int(bw * scale_x), int(bh * scale_y)
        z_obj_x, z_obj_y = zx + zbw // 2, zy + zbh // 2

        trail_points.append((z_obj_x, z_obj_y))
        for i in range(1, len(trail_points)):
            cv2.line(hud, trail_points[i - 1], trail_points[i], (0, 255, 255), 1)

        az_offset = ((obj_x - center_x) / (w / 2)) * (BASE_HORIZONTAL_FOV / 2)
        el_offset = ((center_y - obj_y) / (h / 2)) * (BASE_VERTICAL_FOV / 2)

        if track_streak > CONFIRM_FRAMES:
            d_az, d_el = az_offset - prev_az, el_offset - prev_el
            angular_velocity = math.sqrt(d_az**2 + d_el**2) / dt
            angular_accel = (angular_velocity - prev_vel) / dt
        else:
            angular_velocity, angular_accel = 0.0, 0.0

        prev_az, prev_el = az_offset, el_offset
        prev_vel = angular_velocity

        bar_offset = max(25, zbw // 2 + 18)
        bar_half_h = max(22, zbh // 2 + 12)
        tick_len = 8
        left_x, right_x = z_obj_x - bar_offset, z_obj_x + bar_offset
        top_y, bot_y = z_obj_y - bar_half_h, z_obj_y + bar_half_h
        lock_color = (0, 255, 0) if curr_mode != "BHOT" else (0, 0, 255)

        cv2.line(hud, (left_x, top_y), (left_x, bot_y), lock_color, 2)
        cv2.line(hud, (left_x, top_y), (left_x + tick_len, top_y), lock_color, 2)
        cv2.line(hud, (left_x, bot_y), (left_x + tick_len, bot_y), lock_color, 2)
        cv2.line(hud, (right_x, top_y), (right_x, bot_y), lock_color, 2)
        cv2.line(hud, (right_x, top_y), (right_x - tick_len, top_y), lock_color, 2)
        cv2.line(hud, (right_x, bot_y), (right_x - tick_len, bot_y), lock_color, 2)

        cv2.putText(hud, "STICKY-LKD [REC]", (left_x, max(20, top_y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, lock_color, 2)
        cv2.putText(hud, f"AZ  : {az_offset:+06.2f} DEG", (20, h - 110), cv2.FONT_HERSHEY_SIMPLEX, 0.5, hud_color, 1)
        cv2.putText(hud, f"EL  : {el_offset:+06.2f} DEG", (20, h - 88), cv2.FONT_HERSHEY_SIMPLEX, 0.5, hud_color, 1)
        cv2.putText(hud, f"VEL : {angular_velocity:06.2f} DEG/S", (20, h - 66), cv2.FONT_HERSHEY_SIMPLEX, 0.5, lock_color, 2)
        cv2.putText(hud, f"ACC : {angular_accel:+06.2f} DEG/S2", (20, h - 44), cv2.FONT_HERSHEY_SIMPLEX, 0.5, hud_color, 1)
        cv2.putText(hud, f"SNR DELTA : {snr_diff:.1f}", (w - 250, h - 66), cv2.FONT_HERSHEY_SIMPLEX, 0.5, hud_color, 1)
        cv2.putText(hud, f"THR/GAIN/ACC: {CONTRAST_THRESHOLD}/{night_gain:.1f}x/{len(light_buffer)}", (w - 250, h - 44), cv2.FONT_HERSHEY_SIMPLEX, 0.48, hud_color, 1)

        utc_now = datetime.now(timezone.utc)
        with open(log_filename, mode="a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                utc_now.isoformat(), curr_mode, round(zoom_level, 1), round(night_gain, 1),
                obj_x, obj_y, round(az_offset, 3), round(el_offset, 3),
                round(angular_velocity, 3), round(angular_accel, 3), round(snr_diff, 2),
            ])

        if video_out.isOpened():
            video_out.write(hud)
    elif is_sticky_locked:
        cv2.putText(hud, f"COASTING LOCK ({lost_frames}/12)...", (20, h - 44), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
    elif valid_targets and track_streak < CONFIRM_FRAMES:
        cv2.putText(hud, f"ACQUIRING TARGET ({track_streak}/{CONFIRM_FRAMES})...", (20, h - 44), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    else:
        cv2.putText(hud, f"SCANNING... | THR: {CONTRAST_THRESHOLD} | GAIN: {night_gain:.1f}x | STACK: {light_accum_frames}", (20, h - 44), cv2.FONT_HERSHEY_SIMPLEX, 0.5, hud_color, 1)

    if zoom_level > 1.0:
        pip_w, pip_h = 240, 135
        pip_x, pip_y = w - pip_w - 20, 65
        pip_img = cv2.resize(acc_frame, (pip_w, pip_h))
        rx1, ry1 = int((zx1 / w) * pip_w), int((zy1 / h) * pip_h)
        rx2, ry2 = max(rx1 + 4, int(((zx1 + zw) / w) * pip_w)), max(ry1 + 4, int(((zy1 + zh) / h) * pip_h))
        cv2.rectangle(pip_img, (rx1, ry1), (rx2, ry2), (0, 255, 0), 1)
        if target_locked and target_box is not None:
            px, py = int((target_box[4] / w) * pip_w), int((target_box[5] / h) * pip_h)
            cv2.circle(pip_img, (px, py), 3, (0, 0, 255), -1)
        hud[pip_y : pip_y + pip_h, pip_x : pip_x + pip_w] = pip_img
        cv2.rectangle(hud, (pip_x, pip_y), (pip_x + pip_w, pip_y + pip_h), hud_color, 1)
        cv2.putText(hud, "WIDE RADAR 1.0x", (pip_x + 5, pip_y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 0), 1)

    cv2.putText(hud, "1:Kapat 2:Mod 3:Hassas+ 4:Hassas- 5:Zoom+ 6:Zoom- 7:Gece+ 8:Gece- 9:Kilit 0:Isik+", (20, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, hud_color, 1)

    fps = 1.0 / dt
    prev_time = curr_time
    utc_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    cv2.putText(hud, f"ATFLIR-PRO [STICKY] // {curr_mode} // {zoom_level:.1f}x NAR", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, hud_color, 2)
    cv2.putText(hud, f"FPS: {fps:.1f} | FOV: {curr_hfov:.2f}x{curr_vfov:.2f}", (w - 240, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.48, hud_color, 1)
    cv2.putText(hud, utc_str, (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, hud_color, 1)

    cv2.imshow("ATFLIR PRO UAP OBSERVATORY", hud)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("1"):
        break
    elif key == ord("2"):
        mode_idx = (mode_idx + 1) % len(modes)
    elif key == ord("3"):
        CONTRAST_THRESHOLD = max(10, CONTRAST_THRESHOLD - 5)
    elif key == ord("4"):
        CONTRAST_THRESHOLD = min(150, CONTRAST_THRESHOLD + 5)
    elif key == ord("5"):
        step = 1.0 if zoom_level < 10.0 else 2.5
        zoom_level = min(50.0, round(zoom_level + step, 1))
    elif key == ord("6"):
        step = 1.0 if zoom_level <= 10.0 else 2.5
        zoom_level = max(1.0, round(zoom_level - step, 1))
    elif key == ord("7"):
        night_gain = min(10.0, round(night_gain + 0.5, 2))
    elif key == ord("8"):
        night_gain = max(1.0, round(night_gain - 0.5, 2))
    elif key == ord("9"):
        is_sticky_locked = False
        track_streak = 0
        last_pos = None
        trail_points.clear()
    elif key == ord("0"):
        light_accum_frames = (light_accum_frames % 8) + 1
        light_buffer = deque(light_buffer, maxlen=light_accum_frames)

cap.release()
video_out.release()
cv2.destroyAllWindows()
print(f"Oturum sonlandırıldı. Video ve telemetri raporu kaydedildi: {log_filename}")
