import csv
import glob
import os
import matplotlib.pyplot as plt
import numpy as np

# 1. Masaüstündeki en güncel telemetri CSV dosyasını otomatik bul
csv_files = glob.glob("uap_telemetri*.csv")
if not csv_files:
    print("HATA: Klasörde analiz edilecek 'uap_telemetri...csv' dosyası bulunamadı!")
    exit()

latest_file = max(csv_files, key=os.path.getctime)
print(f"Analiz edilen kara kutu dosyası: {latest_file}\n")

times = []
az_list = []
el_list = []
vel_list = []
acc_list = []
snr_list = []

with open(latest_file, mode="r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for idx, row in enumerate(reader):
        try:
            times.append(idx)
            az_list.append(float(row["Azimuth_Deg"]))
            el_list.append(float(row["Elevation_Deg"]))
            vel_list.append(float(row["Acisal_Hiz_Deg_Sn"]))
            acc_list.append(float(row.get("Acisal_Ivme_Deg_Sn2", 0.0)))
            snr_list.append(float(row["Kontrast_SNR"]))
        except (ValueError, KeyError):
            continue

if len(times) < 3:
    print("UYARI: Grafik çizmek için yeterli kilitlenme verisi yok (en az 3 kare kilitlenmeli).")
    exit()

vel_arr = np.array(vel_list)
acc_arr = np.abs(np.array(acc_list))
snr_arr = np.array(snr_list)

# --- 2. BİLİMSEL KİNEMATİK ÖZET RAPORU ---
max_vel = np.max(vel_arr)
avg_vel = np.mean(vel_arr)
max_acc = np.max(acc_arr)
avg_snr = np.mean(snr_arr)

# Anomali Tespiti (Ani hızlanma veya yüksek açısal hız kontrolü)
anomaly_score = "DÜŞÜK (Standart Uçak / Kuş Rotası)"
if max_acc > 150.0 or max_vel > 45.0:
    anomaly_score = "YÜKSEK (Ani İvmelenme / Anormal Manevra Tespiti!)"
elif max_acc > 60.0 or max_vel > 20.0:
    anomaly_score = "ORTA (Hızlı Hareket / İnceleme Önerilir)"

print("=" * 55)
print("🛸 ATFLIR KARA KUTU TELEMETRİ ANALİZ RAPORU")
print("=" * 55)
print(f"• Toplam Kilitlenme Karesi : {len(times)} kare")
print(f"• Ortalama Açısal Hız     : {avg_vel:.2f} deg/s")
print(f"• Maksimum Açısal Hız     : {max_vel:.2f} deg/s")
print(f"• Maksimum Ani İvmelenme  : {max_acc:.2f} deg/s²")
print(f"• Ortalama Isı/Kontrast   : {avg_snr:.1f} SNR")
print(f"• Kinematik Değerlendirme : {anomaly_score}")
print("=" * 55)

# --- 3. PROFESYONEL GRAFİK ÇİZİMİ ---
plt.style.use("dark_background")
fig, axs = plt.subplots(2, 2, figsize=(13, 8))
fig.suptitle(f"UAP TELEMETRİ & YÖRÜNGE ANALİZİ ({latest_file})", fontsize=13, color="#00f0ff", fontweight="bold")

# Grafik 1: Gökyüzü 2B Uçuş Rotası (Azimuth vs Elevation)
axs[0, 0].plot(az_list, el_list, color="#00ff88", linewidth=1.8, marker="o", markersize=3)
axs[0, 0].scatter(az_list, el_list, color="yellow", s=60, label="Başlangıç", zorder=5)
axs[0, 0].scatter(az_list[-1], el_list[-1], color="red", s=60, label="Bitiş", zorder=5)
axs[0, 0].set_title("Gökyüzü Yörünge Haritası (Azimuth / Elevation)")
axs[0, 0].set_xlabel("Yatay Açı (Derece)")
axs[0, 0].set_ylabel("Dikey Açı (Derece)")
axs[0, 0].grid(True, alpha=0.2)
axs[0, 0].legend()

# Grafik 2: Zaman İçinde Açısal Hız (deg/s)
axs[0, 1].plot(times, vel_list, color="#00f0ff", linewidth=1.8)
axs[0, 1].axhline(avg_vel, color="#ffaa00", linestyle="--", label=f"Ort: {avg_vel:.1f} deg/s")
axs[0, 1].set_title("Açısal Hız Profili (Derece / Saniye)")
axs[0, 1].set_xlabel("Kare (Zaman)")
axs[0, 1].set_ylabel("Hız (deg/s)")
axs[0, 1].grid(True, alpha=0.2)
axs[0, 1].legend()

# Grafik 3: Ani İvmelenme / Manevra Şiddeti (deg/s²)
axs[1, 0].plot(times, acc_list, color="#ff4466", linewidth=1.5)
axs[1, 0].set_title("Açısal İvme ve Manevra Değişimi (deg/s²)")
axs[1, 0].set_xlabel("Kare (Zaman)")
axs[1, 0].set_ylabel("İvme (deg/s²)")
axs[1, 0].grid(True, alpha=0.2)

# Grafik 4: Sinyal / Kontrast Yoğunluğu (SNR)
axs[1, 1].fill_between(times, snr_list, color="#a855f7", alpha=0.35)
axs[1, 1].plot(times, snr_list, color="#c084fc", linewidth=1.5)
axs[1, 1].set_title("Hedef Parlaklık / Kontrast Yoğunluğu (SNR)")
axs[1, 1].set_xlabel("Kare (Zaman)")
axs[1, 1].set_ylabel("Kontrast Farkı")
axs[1, 1].grid(True, alpha=0.2)

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
output_img = latest_file.replace(".csv", "_analiz.png")
plt.savefig(output_img, dpi=150)
print(f"\nGrafik raporu kaydedildi: {output_img}")
plt.show()
