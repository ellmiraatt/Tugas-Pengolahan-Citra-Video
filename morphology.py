
import cv2
import numpy as np

# ==================================================
# 1. MEMBUKA WEBCAM
# ==================================================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Kamera tidak dapat dibuka!")
    raise SystemExit

width = 320
height = 240


# ==================================================
# 2. FUNGSI JUDUL PANEL
# ==================================================
def add_title(image, title):
    image = image.copy()

    cv2.rectangle(
        image, (0, 0), (width, 30),
        (40, 40, 40), -1
    )

    cv2.putText(
        image, title, (10, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55, (255, 255, 255), 2
    )

    return image


# ==================================================
# 3. FUNGSI RESIZE DAN JUDUL
# ==================================================
def make_panel(image, title):
    image = cv2.resize(image, (width, height))

    if len(image.shape) == 2:
        image = cv2.cvtColor(
            image, cv2.COLOR_GRAY2BGR
        )

    return add_title(image, title)


# ==================================================
# 4. FUNGSI KONVERSI HSI
# ==================================================
def convert_hsi(frame):

    rgb = cv2.cvtColor(
        frame, cv2.COLOR_BGR2RGB
    ).astype(np.float32) / 255.0

    R = rgb[:, :, 0]
    G = rgb[:, :, 1]
    B = rgb[:, :, 2]

    # Intensity
    I = (R + G + B) / 3.0

    # Saturation
    minimum = np.minimum(
        np.minimum(R, G), B
    )

    S = np.zeros_like(I)
    valid = I > 0

    S[valid] = 1 - (
        minimum[valid] / I[valid]
    )

    # Hue
    numerator = 0.5 * (
        (R - G) + (R - B)
    )

    denominator = np.sqrt(
        (R - G)**2 +
        (R - B) * (G - B)
    )

    theta = np.zeros_like(I)

    valid_d = denominator > 0

    ratio = np.zeros_like(I)
    ratio[valid_d] = (
        numerator[valid_d] /
        denominator[valid_d]
    )

    ratio = np.clip(ratio, -1, 1)
    theta = np.arccos(ratio)

    H = np.where(
        B <= G,
        theta,
        2 * np.pi - theta
    )

    H = H / (2 * np.pi)

    # Gabungkan HSI untuk visualisasi
    hsi = np.dstack((H, S, I))

    hsi = np.clip(
        hsi * 255, 0, 255
    ).astype(np.uint8)

    return hsi, H, S, I


# ==================================================
# 5. PROSES WEBCAM
# ==================================================
try:

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Gagal membaca frame!")
            break

        # Kamera mirror
        frame = cv2.flip(frame, 1)

        # ==================================================
        # A. COLOR MODEL
        # ==================================================

        # BGR
        bgr = frame.copy()

        # RGB
        rgb = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        # Kembalikan ke BGR agar tampil benar di OpenCV
        rgb_display = cv2.cvtColor(
            rgb, cv2.COLOR_RGB2BGR
        )

        # CMY
        rgb_float = rgb.astype(
            np.float32
        ) / 255.0

        cmy = 1.0 - rgb_float

        cmy_display = (
            cmy * 255
        ).astype(np.uint8)

        # CMYK
        C = cmy[:, :, 0]
        M = cmy[:, :, 1]
        Y = cmy[:, :, 2]

        K = np.minimum(
            np.minimum(C, M), Y
        )

        # Menghindari pembagian nol
        denominator = 1.0 - K

        C_cmyk = np.zeros_like(K)
        M_cmyk = np.zeros_like(K)
        Y_cmyk = np.zeros_like(K)

        valid = denominator > 0

        C_cmyk[valid] = (
            (C[valid] - K[valid]) /
            denominator[valid]
        )

        M_cmyk[valid] = (
            (M[valid] - K[valid]) /
            denominator[valid]
        )

        Y_cmyk[valid] = (
            (Y[valid] - K[valid]) /
            denominator[valid]
        )

        cmyk_cmy = np.dstack((
            C_cmyk, M_cmyk, Y_cmyk
        ))

        cmyk_display = (
            cmyk_cmy * 255
        ).astype(np.uint8)

        k_display = (
            K * 255
        ).astype(np.uint8)

        # HSV
        hsv = cv2.cvtColor(
            frame, cv2.COLOR_BGR2HSV
        )

        # Visualisasi warna asli dari HSV
        hsv_display = cv2.cvtColor(
            hsv, cv2.COLOR_HSV2BGR
        )

        # HSI
        hsi, H, S, I = convert_hsi(frame)

        # ==================================================
        # B. MORPHOLOGICAL IMAGE PROCESSING
        # ==================================================

        # Grayscale
        gray = cv2.cvtColor(
            frame, cv2.COLOR_BGR2GRAY
        )

        # Gaussian Blur
        blur = cv2.GaussianBlur(
            gray, (5, 5), 0
        )

        # Binary Threshold
        _, binary = cv2.threshold(
            blur, 0, 255,
            cv2.THRESH_BINARY +
            cv2.THRESH_OTSU
        )

        # Kernel
        kernel = np.ones(
            (5, 5), np.uint8
        )

        # Erosion
        erosion = cv2.erode(
            binary, kernel, iterations=1
        )

        # Dilation
        dilation = cv2.dilate(
            binary, kernel, iterations=1
        )

        # Opening
        opening = cv2.morphologyEx(
            binary,
            cv2.MORPH_OPEN,
            kernel
        )

        # Closing
        closing = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            kernel
        )

        # ==================================================
        # C. MEMBUAT PANEL COLOR MODEL
        # ==================================================

        panels_color = [
            make_panel(bgr, "BGR - ORIGINAL"),
            make_panel(rgb_display, "RGB"),
            make_panel(cmy_display, "CMY"),
            make_panel(cmyk_display, "CMYK - CMY"),
            make_panel(k_display, "CMYK - K"),
            make_panel(hsv_display, "HSV - RECONSTRUCTED"),
            make_panel(hsi, "HSI - H S I")
        ]

        # ==================================================
        # D. MEMBUAT PANEL MORPHOLOGY
        # ==================================================

        panels_morph = [
            make_panel(gray, "GRAYSCALE"),
            make_panel(binary, "BINARY"),
            make_panel(erosion, "EROSION"),
            make_panel(dilation, "DILATION"),
            make_panel(opening, "OPENING"),
            make_panel(closing, "CLOSING")
        ]

        # ==================================================
        # E. MENGGABUNGKAN PANEL COLOR MODEL
        # ==================================================

        color_row1 = np.hstack(
            panels_color[0:3]
        )

        color_row2 = np.hstack(
            panels_color[3:6]
        )

        color_row3 = np.hstack((
            panels_color[6],
            np.zeros_like(panels_color[0]),
            np.zeros_like(panels_color[0])
        ))

        color_result = np.vstack((
            color_row1,
            color_row2,
            color_row3
        ))

        # ==================================================
        # F. MENGGABUNGKAN PANEL MORPHOLOGY
        # ==================================================

        morph_row1 = np.hstack(
            panels_morph[0:3]
        )

        morph_row2 = np.hstack(
            panels_morph[3:6]
        )

        morph_result = np.vstack((
            morph_row1,
            morph_row2
        ))

        # ==================================================
        # G. MENAMPILKAN HASIL
        # ==================================================

        cv2.imshow(
            "COLOR MODEL",
            color_result
        )

        cv2.imshow(
            "MORPHOLOGICAL IMAGE PROCESSING",
            morph_result
        )

        # Tekan Q untuk keluar
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:

    cap.release()
    cv2.destroyAllWindows()

    print("Program selesai!")
