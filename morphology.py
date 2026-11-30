
import cv2
import numpy as np

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Kamera tidak dapat dibuka!")
    raise SystemExit

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            break

        # BGR ke RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_display = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        # BGR ke CMYK (perhitungan manual)
        bgr = frame.astype(np.float32) / 255.0
        B, G, R = cv2.split(bgr)

        K = 1 - np.maximum(np.maximum(R, G), B)
        denominator = np.where(K == 1, 1, 1 - K)

        C = (1 - R - K) / denominator
        M = (1 - G - K) / denominator
        Y = (1 - B - K) / denominator

        cmy = np.stack((C, M, Y), axis=2)
        cmyk_display = np.clip(cmy * 255, 0, 255).astype(np.uint8)

        # BGR ke HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        hsv_display = hsv.copy()
        hsv_display[:, :, 0] = (
            hsv[:, :, 0].astype(np.float32) * 255 / 179
        ).astype(np.uint8)

        # BGR ke HSI (manual)
        jumlah = R + G + B
        jumlah_aman = np.where(jumlah == 0, 1, jumlah)

        I = jumlah / 3
        minimum = np.minimum(np.minimum(R, G), B)
        S = 1 - (3 * minimum / jumlah_aman)
        S = np.where(jumlah == 0, 0, S)

        pembilang = 0.5 * ((R - G) + (R - B))
        penyebut = np.sqrt(
            (R - G)**2 + (R - B) * (G - B)
        )

        penyebut_aman = np.where(penyebut == 0, 1, penyebut)
        rasio = np.clip(pembilang / penyebut_aman, -1, 1)

        H = np.degrees(np.arccos(rasio))
        H = np.where(B > G, 360 - H, H)
        H = np.where(penyebut == 0, 0, H)

        hsi = np.stack((H / 360, S, I), axis=2)
        hsi_display = np.clip(hsi * 255, 0, 255).astype(np.uint8)

        # Menampilkan hasil
        cv2.imshow("Original", frame)
        cv2.imshow("RGB", rgb_display)
        cv2.imshow("CMYK (C-M-Y)", cmyk_display)
        cv2.imshow("HSV", hsv_display)
        cv2.imshow("HSI", hsi_display)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
