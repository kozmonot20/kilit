    # 3. LANCZOS4 SÜPER NET ZOOM VE KONTRAST İŞLEME
    if zoom_level > 1.0:
        zw = max(32, int(w / zoom_level))
        zh = max(32, int(h / zoom_level))

        zx1 = max(0, min(w - zw, pan_x - zw // 2))
        zy1 = max(0, min(h - zh, pan_y - zh // 2))

        cropped = stacked_frame[zy1 : zy1 + zh, zx1 : zx1 + zw]
        zoomed_frame = cv2.resize(
            cropped, (w, h), interpolation=cv2.INTER_LANCZOS4
        )

        gaussian = cv2.GaussianBlur(zoomed_frame, (0, 0), 1.5)
        zoomed_frame = cv2.addWeighted(zoomed_frame, 1.8, gaussian, -0.8, 0)
    else:
        zx1, zy1, zw, zh = 0, 0, w, h
        zoomed_frame = stacked_frame

    gray_zoomed = cv2.cvtColor(zoomed_frame, cv2.COLOR_BGR2GRAY)
    clahe_zoom = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_zoomed = clahe_zoom.apply(gray_zoomed)

    display_img = (
        cv2.bitwise_not(enhanced_zoomed)
        if mode == "BHOT"
        else enhanced_zoomed
    )
    hud = cv2.cvtColor(display_img, cv2.COLOR_GRAY2BGR)
    hud_color = (220, 255, 220)

    # Merkez Nişangah
    cv2.line(hud, (center_x - 35, center_y), (center_x - 10, center_y), hud_color, 1)
    cv2.line(hud, (center_x + 10, center_y), (center_x + 35, center_y), hud_color, 1)
    cv2.line(hud, (center_x, center_y - 35), (center_x, center_y - 10), hud_color, 1)
    cv2.line(hud, (center_x, center_y + 10), (center_x, center_y + 35), hud_color, 1)

    curr_time = time.perf_counter()
    dt = curr_time - prev_time if (curr_time - prev_time) > 0 else 0.001
    curr_hfov = BASE_HORIZONTAL_FOV / zoom_level
    curr_vfov = BASE_VERTICAL_FOV / zoom_level

    # 4. Kilitlenme Kutusu ve Telemetri Çizimi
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

        cv2.rectangle(
            hud, (zx - 10, zy - 10), (zx + zbw + 10, zy + zbh + 10), (0, 255, 0), 2
        )
        cv2.line(hud, (center_x, center_y), (z_obj_x, z_obj_y), (0, 255, 0), 1)

        cv2.putText(
            hud,
            "AUTO-PAN LOCKED [REC]",
            (zx - 10, max(20, zy - 16)),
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
    elif valid_targets and track_streak < CONFIRM_FRAMES:
        cv2.putText(
            hud,
            f"ANALYZING TARGET ({track_streak}/{CONFIRM_FRAMES})...",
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

    # Alt Tuş Rehberi
    cv2.putText(
        hud,
        "[1]Kapat [2]Termal [3]Hassas+ [4]Hassas- [5]Net Zoom+ (20x) [6]Zoom-",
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
        f"FLIR LANCZOS-HD // {mode} // ZOOM: {zoom_level:.1f}x",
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
        step = 0.5 if zoom_level < 5.0 else 1.0
        zoom_level = min(20.0, round(zoom_level + step, 1))
    elif key == ord("6"):
        step = 0.5 if zoom_level <= 5.0 else 1.0
        zoom_level = max(1.0, round(zoom_level - step, 1))

cap.release()
video_out.release()
cv2.destroyAllWindows()
print("Sistem kapatıldı. Kayıtlar masaüstüne işlendi.")
