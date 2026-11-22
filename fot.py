from datetime import datetime
import os
import cv2
import numpy as np

print("=== ATFLIR ULTRA-FORENSIC PHOTO PRO ===")
file_path = input("Analiz edilecek fotoğraf yolunu girin (veya sürükleyip bırakın): ").strip().strip('"').strip("'")

if not os.path.exists(file_path):
    print("HATA: Dosya bulunamadı!")
    exit()

raw_bgr = cv2.imread(file_path)
if raw_bgr is None:
    print("HATA: Görüntü dosyası okunamadı!")
    exit()

# Çalışma alanını standartlaştır (1280x720) ve orijinali koru
BASE_W, BASE_H = 1280, 720
orig_h, orig_w = raw_bgr.shape[:2]
base_img = cv2.resize(raw_bgr, (BASE_W, BASE_H), interpolation=cv2.INTER_LANCZOS4)

# Sistem Parametreleri
zoom_level = 1.0
pan_x, pan_y = BASE_W // 2, BASE_H // 2
gain_val = 1.0
gamma_val = 1.0
clahe_limit = 3.5
denoise_strength = 3  # Gürültü temizleme seviyesi (0-15)
edge_overlay = False  # Yapısal kenar hattı çizimi (Canny)
show_grid = True      # Açısal ve piksel ölçüm ızgarası

modes = [
    "ORJINAL-HD",       # 0: Temizlenmiş doğal görünüm
    "WHOT-PRO",         # 1: Beyaz Sıcak (Kontrast artırılmış)
    "BHOT-PRO",         # 2: Siyah Sıcak (Ters kontrast - gölge analizi)
    "IRONBOW-THERMAL",  # 3: Sahte Renkli Parlaklık/Isı Katmanları
    "JET-SPECTRUM",     # 4: Yüksek Hassasiyetli Piksel Yoğunluk Haritası
    "STARLIGHT-ENH",    # 5: Karanlık Bölge Kurtarma (Düşük Işık)
    "STRUCTURAL-EDGE",  # 6: Saf Yapısal Hat ve Silüet Çıkarıcı
]
mode_idx = 0

def apply_gamma(image, gamma):
    if abs(gamma - 1.0) < 0.05:
        return image
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)
def process_frame(img, mode, zoom, px, py, gain, gamma, c_limit, denoise, show_edges):
    h, w = img.shape[:2]

    # 1. Akıllı ROI Kırpma ve Lanczos4 Süper Çözünürlük Büyütme
    if zoom > 1.0:
        zw = max(16, int(w / zoom))
        zh = max(10, int(h / zoom))
        zx1 = max(0, min(w - zw, px - zw // 2))
        zy1 = max(0, min(h - zh, py - zh // 2))
        cropped = img[zy1 : zy1 + zh, zx1 : zx1 + zw]
        work = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LANCZOS4)
    else:
        zx1, zy1, zw, zh = 0, 0, w, h
        work = img.copy()

    # 2. Sıkıştırma Artefaktı ve Gren Temizleme (Non-Local Means Denoising)
    if denoise > 0:
        work = cv2.fastNlMeansDenoisingColored(work, None, denoise, denoise, 7, 21)

    # 3. Kazanç (Gain) ve Gamma Düzeltmesi (Karanlık bölgeleri açar)
    if gain != 1.0:
        work = cv2.convertScaleAbs(work, alpha=gain, beta=0)
    work = apply_gamma(work, gamma)

    # 4. Adaptif Kontrast Eşitleme (CLAHE)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=max(0.5, c_limit), tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Hafif keskinleştirme çekirdeği (Kenar detayları için)
    sharp_kernel = np.array([[0, -0.5, 0], [-0.5, 3.0, -0.5], [0, -0.5, 0]])
    enhanced = cv2.filter2D(enhanced, -1, sharp_kernel)

    # 5. Spektral Görünüm Modları
    if mode == "ORJINAL-HD":
        hud = work.copy()
        hud_color = (0, 255, 0)
    elif mode == "WHOT-PRO":
        hud = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
        hud_color = (200, 255, 200)
    elif mode == "BHOT-PRO":
        hud = cv2.cvtColor(cv2.bitwise_not(enhanced), cv2.COLOR_GRAY2BGR)
        hud_color = (0, 0, 255)
    elif mode == "IRONBOW-THERMAL":
        hud = cv2.applyColorMap(enhanced, cv2.COLORMAP_INFERNO)
        hud_color = (255, 255, 255)
    elif mode == "JET-SPECTRUM":
        hud = cv2.applyColorMap(enhanced, cv2.COLORMAP_JET)
        hud_color = (255, 255, 255)
    elif mode == "STARLIGHT-ENH":
        boosted = cv2.normalize(enhanced, None, 0, 255, cv2.NORM_MINMAX)
        hud = cv2.merge([
            np.clip(boosted * 0.3, 0, 255).astype(np.uint8),
            np.clip(boosted * 1.2, 0, 255).astype(np.uint8),
            np.clip(boosted * 0.2, 0, 255).astype(np.uint8),
        ])
        hud_color = (120, 255, 120)
    else:  # STRUCTURAL-EDGE
        edges = cv2.Canny(enhanced, 40, 120)
        hud = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        hud[:, :, 1] = edges  # Yeşil fosfor hatlar
        hud_color = (0, 255, 255)

    # İsteğe Bağlı Yapısal Kontur Bindirmesi (V tuşu)
    if show_edges and mode != "STRUCTURAL-EDGE":
        edges = cv2.Canny(enhanced, 50, 140)
        hud[edges > 0] = (0, 255, 255)

    return hud, hud_color, enhanced, (zx1, zy1, zw, zh)
print("Kontroller Aktif! Pencere açıkken tuşları kullanın.")

while True:
    curr_mode = modes[mode_idx]
    hud, hud_color, gray_data, (zx1, zy1, zw, zh) = process_frame(
        base_img, curr_mode, zoom_level, pan_x, pan_y,
        gain_val, gamma_val, clahe_limit, denoise_strength, edge_overlay
    )

    cx, cy = BASE_W // 2, BASE_H // 2

    # 1. Merkez Nişangah ve Ölçüm Izgarası
    if show_grid:
        cv2.line(hud, (cx - 60, cy), (cx - 12, cy), hud_color, 1)
        cv2.line(hud, (cx + 12, cy), (cx + 60, cy), hud_color, 1)
        cv2.line(hud, (cx, cy - 60), (cx, cy - 12), hud_color, 1)
        cv2.line(hud, (cx, cy + 12), (cx, cy + 60), hud_color, 1)
        for r in:
            cv2.circle(hud, (cx, cy), r, hud_color, 1, lineType=cv2.LINE_AA)

    # 2. Merkez Bölge Parlaklık ve SNR Analizi
    roi_center = gray_data[cy - 60 : cy + 60, cx - 60 : cx + 60]
    bg_noise = float(np.percentile(gray_data, 15))
    peak_val = float(np.max(roi_center))
    mean_val = float(np.mean(roi_center))
    snr_score = max(0.0, peak_val - bg_noise)

    # 3. Sağ Üst Geniş Açı Radar (PiP)
    if zoom_level > 1.0:
        pip_w, pip_h = 220, 124
        px1, py1 = BASE_W - pip_w - 20, 60
        pip_img = cv2.resize(base_img, (pip_w, pip_h))
        rx1, ry1 = int((zx1 / BASE_W) * pip_w), int((zy1 / BASE_H) * pip_h)
        rx2 = max(rx1 + 4, int(((zx1 + zw) / BASE_W) * pip_w))
        ry2 = max(ry1 + 4, int(((zy1 + zh) / BASE_H) * pip_h))
        cv2.rectangle(pip_img, (rx1, ry1), (rx2, ry2), (0, 255, 0), 1)
        hud[py1 : py1 + pip_h, px1 : px1 + pip_w] = pip_img
        cv2.rectangle(hud, (px1, py1), (px1 + pip_w, py1 + pip_h), hud_color, 1)
        cv2.putText(hud, "WIDE REF 1.0x", (px1 + 5, py1 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 0), 1)

    # 4. Telemetri ve Adli Analiz Verileri (OSD)
    cv2.putText(hud, f"ATFLIR FORENSIC-PHOTO // {curr_mode} // {zoom_level:.1f}x", (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, hud_color, 2)
    cv2.putText(hud, f"SRC RES: {orig_w}x{orig_h} | DENOISE: {denoise_strength}", (20, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.45, hud_color, 1)

    cv2.putText(hud, f"PEAK LUMA : {peak_val:.1f} / 255", (20, BASE_H - 110), cv2.FONT_HERSHEY_SIMPLEX, 0.48, hud_color, 1)
    cv2.putText(hud, f"MEAN LUMA : {mean_val:.1f} | BG: {bg_noise:.1f}", (20, BASE_H - 88), cv2.FONT_HERSHEY_SIMPLEX, 0.48, hud_color, 1)
    cv2.putText(hud, f"SNR DELTA : {snr_score:.1f}", (20, BASE_H - 66), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2)
    cv2.putText(hud, f"GAIN: {gain_val:.1f}x | GAMMA: {gamma_val:.2f} | CLAHE: {clahe_limit:.1f}", (20, BASE_H - 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, hud_color, 1)

    cv2.putText(hud, "2:Mod | 5/6:Zoom | 7/8:Gain | Q/E:Gamma | Z/X:CLAHE | N/M:Denoise | V:Kenar | G:Izgara | P:Kaydet | WASD:Gez | 1:Cik", (20, BASE_H - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, hud_color, 1)

    cv2.imshow("ATFLIR ULTRA-FORENSIC PHOTO PRO", hud)
    key = cv2.waitKey(20) & 0xFF

    if key == ord("1"):
        break
    elif key == ord("2"):
        mode_idx = (mode_idx + 1) % len(modes)
    elif key == ord("5"):
        step = 1.0 if zoom_level < 10.0 else 2.5
        zoom_level = min(50.0, round(zoom_level + step, 1))
    elif key == ord("6"):
        step = 1.0 if zoom_level <= 10.0 else 2.5
        zoom_level = max(1.0, round(zoom_level - step, 1))
    elif key == ord("7"):
        gain_val = min(5.0, round(gain_val + 0.2, 1))
    elif key == ord("8"):
        gain_val = max(0.5, round(gain_val - 0.2, 1))
    elif key in [ord("q"), ord("Q")]:
        gamma_val = max(0.2, round(gamma_val - 0.1, 2))
    elif key in [ord("e"), ord("E")]:
        gamma_val = min(3.0, round(gamma_val + 0.1, 2))
    elif key in [ord("z"), ord("Z")]:
        clahe_limit = min(12.0, round(clahe_limit + 0.5, 1))
    elif key in [ord("x"), ord("X")]:
        clahe_limit = max(0.5, round(clahe_limit - 0.5, 1))
    elif key in [ord("n"), ord("N")]:
        denoise_strength = min(15, denoise_strength + 1)
    elif key in [ord("m"), ord("M")]:
        denoise_strength = max(0, denoise_strength - 1)
    elif key in [ord("v"), ord("V")]:
        edge_overlay = not edge_overlay
    elif key in [ord("g"), ord("G")]:
        show_grid = not show_grid
    elif key in [ord("p"), ord("P")]:
        out_name = f"forensic_analiz_{curr_mode}_{datetime.now().strftime('%H%M%S')}.png"
        cv2.imwrite(out_name, hud)
        print(f"[KAYDEDİLDİ] Yüksek çözünürlüklü analiz çıktısı: {out_name}")
    elif key in [ord("w"), ord("W")]:
        pan_y = max(0, pan_y - max(2, int(20 / zoom_level)))
    elif key in [ord("s"), ord("S")]:
        pan_y = min(BASE_H, pan_y + max(2, int(20 / zoom_level)))
    elif key in [ord("a"), ord("A")]:
        pan_x = max(0, pan_x - max(2, int(20 / zoom_level)))
    elif key in [ord("d"), ord("D")]:
        pan_x = min(BASE_W, pan_x + max(2, int(20 / zoom_level)))

cv2.destroyAllWindows()
