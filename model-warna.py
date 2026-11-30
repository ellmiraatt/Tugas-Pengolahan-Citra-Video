
import cv2
import numpy as np

# ==========================================
# 1. MEMBUKA WEBCAM
# ==========================================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Kamera tidak dapat dibuka!")
    raise SystemExit

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Gagal membaca frame kamera!")
            break

        # OpenCV menggunakan format BGR
        bgr = frame.copy()

        # ==========================================
        # 2. KONVERSI BGR KE RGB
        # ==========================================
        rgb = cv2.cvtColor(
            bgr, cv2.COLOR_BGR2RGB
        )

        # Konversi kembali ke BGR agar imshow
        # menampilkan warna RGB dengan benar
        rgb_display = cv2.cvtColor(
            rgb, cv2.COLOR_RGB2BGR
        )

        # ==========================================
        # 3. KONVERSI BGR KE CMYK
        # Perhitungan manual
        # ==========================================
        bgr_float = bgr.astype(np.float32) / 255.0

        B = bgr_float[:, :, 0]
        G = bgr_float[:, :, 1]
        R = bgr_float[:, :, 2]

        # Menghitung komponen K (Black)
        K = 1 - np.maximum(
            np.maximum(R, G), B
        )

        # Menghindari pembagian dengan nol
        denominator = np.maximum(1 - K, 1e-10)

        # Menghitung komponen CMY
        C = (1 - R - K) / denominator
        M = (1 - G - K) / denominator
        Y = (1 - B - K) / denominator

        # Menampilkan komponen K secara terpisah
        cmyk_display = np.stack(
            (C, M, Y), axis=2
        )

        cmyk_display = np.clip(
            cmyk_display * 255, 0, 255
        ).astype(np.uint8)

        k_display = np.clip(
            K * 255, 0, 255
        ).astype(np.uint8)

        # ==========================================
        # 4. KONVERSI BGR KE HSV
        # ==========================================
        hsv = cv2.cvtColor(
            bgr, cv2.COLOR_BGR2HSV
        )

        # Normalisasi H agar rentangnya 0-255
        H_hsv = (
            hsv[:, :, 0].astype(np.float32)
            * 255 / 179
        )

        S_hsv = hsv[:, :, 1]
        V_hsv = hsv[:, :, 2]

        hsv_display = np.stack(
            (H_hsv, S_hsv, V_hsv), axis=2
        ).astype(np.uint8)

        # ==========================================
        # 5. KONVERSI BGR KE HSI
        # Perhitungan manual
        # ==========================================
        jumlah = R + G + B

        jumlah_aman = np.where(
            jumlah == 0, 1, jumlah
        )

        # Intensity
        I = jumlah / 3.0

        # Saturation
        minimum = np.minimum(
            np.minimum(R, G), B
        )

        S = 1 - (3 * minimum / jumlah_aman)
        S = np.where(jumlah == 0, 0, S)

        # Hue
        pembilang = 0.5 * (
            (R - G) + (R - B)
        )

        penyebut = np.sqrt(
            (R - G) ** 2
            + (R - B) * (G - B)
        )

        penyebut_aman = np.where(
            penyebut == 0, 1, penyebut
        )

        rasio = np.clip(
            pembilang / penyebut_aman,
            -1, 1
        )

        H = np.degrees(
            np.arccos(rasio)
        )

        H = np.where(
            B > G, 360 - H, H
        )

        H = np.where(
            penyebut == 0, 0, H
        )

        # Normalisasi HSI ke rentang 0-255
        H_display = H * 255 / 360
        S_display = S * 255
        I_display = I * 255

        hsi_display = np.stack(
            (H_display, S_display, I_display),
            axis=2
        )

        hsi_display = np.clip(
            hsi_display, 0, 255
        ).astype(np.uint8)

        # ==========================================
        # 6. MENAMPILKAN HASIL
        # ==========================================
        cv2.imshow("Original - BGR", bgr)
        cv2.imshow("RGB", rgb_display)

        cv2.imshow(
            "CMYK - Channel C M Y", cmyk_display
        )

        cv2.imshow(
            "CMYK - Channel K", k_display
        )

        cv2.imshow("HSV", hsv_display)
        cv2.imshow("HSI", hsi_display)

        # ==========================================
        # 7. KELUAR DARI PROGRAM
        # ==========================================
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("Program selesai!")
