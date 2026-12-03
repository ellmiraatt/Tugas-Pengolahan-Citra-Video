
import cv2
import numpy as np

# 1. MEMBUKA WEBCAM
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Kamera tidak dapat dibuka!")
    raise SystemExit

# Ukuran setiap panel
width = 320
height = 240



# 2. MENAMBAHKAN JUDUL
def add_title(image, title):
    image = image.copy()

    cv2.rectangle(
        image, (0, 0), (width, 30),
        (40, 40, 40), -1
    )

    cv2.putText(
        image, title, (10, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6, (255, 255, 255), 2
    )

    return image


try:
    while True:

       
        # 3. MEMBACA FRAME WEBCAM
        ret, frame = cap.read()

        if not ret:
            print("Gagal membaca frame!")
            break

        # Membuat kamera mirror
        frame = cv2.flip(frame, 1)

       
        # 4. KONVERSI BGR KE RGB
        rgb = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        rgb_display = cv2.cvtColor(
            rgb, cv2.COLOR_RGB2BGR
        )

    
        # 5. KONVERSI BGR KE CMY
        bgr_float = frame.astype(
            np.float32
        ) / 255.0

        B = bgr_float[:, :, 0]
        G = bgr_float[:, :, 1]
        R = bgr_float[:, :, 2]

        # Rumus CMY
        C = 1 - R
        M = 1 - G
        Y = 1 - B

        cmy = np.stack(
            (C, M, Y), axis=2
        )

        cmy_display = np.clip(
            cmy * 255, 0, 255
        ).astype(np.uint8)


        # 6. KONVERSI BGR KE CMYK
        K = 1 - np.maximum(
            np.maximum(R, G), B
        )

        denominator = np.maximum(
            1 - K, 1e-10
        )

        C_k = (1 - R - K) / denominator
        M_k = (1 - G - K) / denominator
        Y_k = (1 - B - K) / denominator

        # Tampilan C, M, Y dari CMYK
        cmyk_display = np.stack(
            (C_k, M_k, Y_k), axis=2
        )

        cmyk_display = np.clip(
            cmyk_display * 255, 0, 255
        ).astype(np.uint8)

        # Tampilan K (Black)
        k_display = np.clip(
            K * 255, 0, 255
        ).astype(np.uint8)

        k_display = cv2.cvtColor(
            k_display, cv2.COLOR_GRAY2BGR
        )

     
        # 7. KONVERSI BGR KE HSV
        hsv = cv2.cvtColor(
            frame, cv2.COLOR_BGR2HSV
        )

        H_hsv = (
            hsv[:, :, 0].astype(np.float32)
            * 255 / 179
        )

        S_hsv = hsv[:, :, 1]
        V_hsv = hsv[:, :, 2]

        hsv_display = np.stack(
            (H_hsv, S_hsv, V_hsv), axis=2
        ).astype(np.uint8)


        # 8. KONVERSI BGR KE HSI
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

        S = np.where(
            jumlah == 0, 0, S
        )

        # Hue
        pembilang = 0.5 * (
            (R - G) + (R - B)
        )

        penyebut = np.sqrt(
            (R - G)**2 +
            (R - B) * (G - B)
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

        # Menggabungkan H, S, I
        hsi_display = np.stack(
            (H / 360, S, I), axis=2
        )

        hsi_display = np.clip(
            hsi_display * 255, 0, 255
        ).astype(np.uint8)


        # 9. MENGUBAH UKURAN SEMUA TAMPILAN
        original = cv2.resize(
            frame, (width, height)
        )

        rgb_display = cv2.resize(
            rgb_display, (width, height)
        )

        cmy_display = cv2.resize(
            cmy_display, (width, height)
        )

        cmyk_display = cv2.resize(
            cmyk_display, (width, height)
        )

        k_display = cv2.resize(
            k_display, (width, height)
        )

        hsv_display = cv2.resize(
            hsv_display, (width, height)
        )

        hsi_display = cv2.resize(
            hsi_display, (width, height)
        )

        # 10. MENAMBAHKAN JUDUL
        original = add_title(
            original, "ORIGINAL - BGR"
        )

        rgb_display = add_title(
            rgb_display, "RGB"
        )

        cmy_display = add_title(
            cmy_display, "CMY"
        )

        cmyk_display = add_title(
            cmyk_display, "CMYK - C M Y"
        )

        k_display = add_title(
            k_display, "CMYK - K (BLACK)"
        )

        hsv_display = add_title(
            hsv_display, "HSV"
        )

        hsi_display = add_title(
            hsi_display, "HSI"
        )

        # 11. MENGGABUNGKAN SEMUA TAMPILAN

        # Baris pertama
        baris_atas = np.hstack((
            original,
            rgb_display,
            cmy_display
        ))

        # Baris kedua
        baris_tengah = np.hstack((
            cmyk_display,
            k_display,
            hsv_display
        ))

        # Baris ketiga
        baris_bawah = np.hstack((
            hsi_display,
            np.zeros_like(original),
            np.zeros_like(original)
        ))

        # Menggabungkan tiga baris
        hasil = np.vstack((
            baris_atas,
            baris_tengah,
            baris_bawah
        ))

        
        # 12. MENAMPILKAN HASIL
        cv2.imshow(
            "KONVERSI MODEL WARNA",
            hasil
        )

        # Tekan Q untuk keluar
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:


    # 13. MENUTUP WEBCAM
    cap.release()
    cv2.destroyAllWindows()

    print("Program selesai!")
