"""
CODE TEST - IMPROVED v2
Nhận dạng từ "FOUR" và "FIVE" dựa trên FFT
Cải tiến v2: đồng bộ 12 đặc trưng với Code_Training_Improved.py
"""

import os
import numpy as np
import wave
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from scipy.signal import savgol_filter


# ============================================================
# CÁC THAM SỐ CÓ THỂ ĐIỀU CHỈNH
# ============================================================
FOUR_DIR   = "D:/FFT/Database/Testing/WAV/four/"
FIVE_DIR   = "D:/FFT/Database/Testing/WAV/five/"
MODEL_FILE = "rf_model_improved.pkl"
SCALER_FILE= "scaler.pkl"


# ============================================================
# ĐỌC FILE WAV
# ============================================================
def doc_wav(duong_dan):
    """Đọc file WAV, chuẩn hóa về [-1, 1], chuyển về mono."""
    with wave.open(duong_dan, 'rb') as wav:
        kenh      = wav.getnchannels()
        bytes_mau = wav.getsampwidth()
        fs        = wav.getframerate()
        so_mau    = wav.getnframes()
        data      = wav.readframes(so_mau)

    tin_hieu = np.frombuffer(data, dtype=np.int16).astype(np.float64)
    tin_hieu /= 32768.0

    if kenh == 2:
        tin_hieu = tin_hieu.reshape(-1, 2).mean(axis=1)

    return tin_hieu, fs


# ============================================================
# TIỀN XỬ LÝ (GIỐNG HỆT CODE TRAIN)
# ============================================================
def tien_xu_ly(tin_hieu, fs):
    """
    Làm mượt tín hiệu bằng Savitzky-Golay filter.
    PHẢI giống hàm tien_xu_ly() trong Code_Training_Improved.py
    để đặc trưng nhất quán giữa train và test.
    """
    if len(tin_hieu) > 50:
        try:
            tin_hieu = savgol_filter(tin_hieu, window_length=11, polyorder=3)
        except Exception:
            pass
    return tin_hieu


# ============================================================
# FFT VÀ TÍNH BIN (GIỐNG HỆT CODE TRAIN)
# ============================================================
def tim_bin(f, fs, N):
    """
    Tính index bin FFT tương ứng với tần số analog.
    Công thức: k = round(f * N / fs)
    """
    return round(N * f / fs)


def tinh_fft(tin_hieu):
    """Tính FFT, trả về biên độ một phía."""
    N        = len(tin_hieu)
    fft_vals = np.fft.fft(tin_hieu)
    bien_do  = np.abs(fft_vals)[: N // 2]
    return bien_do, N


# ============================================================
# TRÍCH ĐẶC TRƯNG (12 ĐẶC TRƯNG — ĐỒNG BỘ HOÀN TOÀN VỚI CODE TRAIN)
# ============================================================
SO_DAC_TRUNG = 12   # phải khớp với Code_Training_Improved.py


def trich_dac_trung(tin_hieu, fs):
    """
    Trích 12 đặc trưng từ phổ FFT.
    Hàm này ĐỒNG BỘ hoàn toàn với Code_Training_Improved.py.

    9 đặc trưng gốc: tỉ lệ/năng lượng các dải tần FFT
    3 đặc trưng mới:
      10. Spectral Centroid (Hz)        : tần số trung bình có trọng số biên độ
      11. E(0-500Hz) / E_total          : tỉ lệ năng lượng rất thấp tần
      12. Peak Frequency (Hz)           : tần số có biên độ FFT lớn nhất
    """
    tin_hieu = tien_xu_ly(tin_hieu, fs)
    bien_do, N = tinh_fft(tin_hieu)
    tan_so_truc = np.fft.fftfreq(N, d=1.0/fs)[: N // 2]

    def nang_luong(f1, f2):
        k1 = tim_bin(f1, fs, N)
        k2 = tim_bin(f2, fs, N)
        if k2 >= len(bien_do):
            return None
        return np.sum(bien_do[k1:k2])

    def ti_le_vung(f_low_hi, f_hi_hi):
        k_mid = tim_bin(f_low_hi, fs, N)
        k_hi  = tim_bin(f_hi_hi,  fs, N)
        if k_hi >= len(bien_do):
            return None
        e1 = np.sum(bien_do[1 : k_mid])
        e2 = np.sum(bien_do[k_mid : k_hi])
        return e1 / (e2 + 1e-6)

    dac_trung = []

    # 1–3: Tỉ lệ năng lượng
    v = ti_le_vung(2000, 4000); (dac_trung.append(v) if v is not None else None)
    v = ti_le_vung(3000, 5000); (dac_trung.append(v) if v is not None else None)
    v = ti_le_vung(4000, 6000); (dac_trung.append(v) if v is not None else None)

    # 4–6: Năng lượng dải
    v = nang_luong(2500, 3500); (dac_trung.append(v) if v is not None else None)
    v = nang_luong(3500, 4500); (dac_trung.append(v) if v is not None else None)
    v = nang_luong(1000, 2000); (dac_trung.append(v) if v is not None else None)

    # 7: Tỉ lệ E(0-1000) / E(1000-3000)
    k1 = tim_bin(1000, fs, N)
    k2 = tim_bin(3000, fs, N)
    if k2 < len(bien_do):
        e1 = np.sum(bien_do[1:k1])
        e2 = np.sum(bien_do[k1:k2])
        dac_trung.append(e1 / (e2 + 1e-6))

    # 8: Năng lượng dải 3000-4000 Hz
    v = nang_luong(3000, 4000); (dac_trung.append(v) if v is not None else None)

    # 9: Tỉ lệ E(2000-3000) / E(3000-5000)
    k1 = tim_bin(2000, fs, N)
    k2 = tim_bin(3000, fs, N)
    k3 = tim_bin(5000, fs, N)
    if k3 < len(bien_do):
        e1 = np.sum(bien_do[k1:k2])
        e2 = np.sum(bien_do[k2:k3])
        dac_trung.append(e1 / (e2 + 1e-6))

    # 10: Spectral Centroid
    tong_bien_do = np.sum(bien_do) + 1e-6
    centroid = np.sum(tan_so_truc * bien_do) / tong_bien_do
    dac_trung.append(centroid)

    # 11: Tỉ lệ E(0-500Hz) / E_total
    k_500 = tim_bin(500, fs, N)
    e_rat_thap = np.sum(bien_do[1:k_500])
    dac_trung.append(e_rat_thap / tong_bien_do)

    # 12: Peak Frequency
    k_peak = np.argmax(bien_do[1:]) + 1
    f_peak = k_peak * fs / N
    dac_trung.append(f_peak)

    return dac_trung


# ============================================================
# VISUALIZE KẾT QUẢ
# ============================================================
def ve_confusion_matrix(y_true, y_pred):
    """Vẽ confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=['FOUR', 'FIVE'])
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['FOUR', 'FIVE'])
    disp.plot(ax=ax, colorbar=True, cmap='Blues')
    ax.set_title('Confusion Matrix - Test Set', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('confusion_matrix_test.png', dpi=120, bbox_inches='tight')
    plt.close()
    print("  => Đã lưu: confusion_matrix_test.png")


def ve_fft_sai(duong_dan, nhan_that, nhan_du_doan, fs):
    """Vẽ phổ FFT của file bị nhận dạng sai để phân tích."""
    ten = os.path.basename(duong_dan)
    tin_hieu_goc, _ = doc_wav(duong_dan)
    tin_hieu = tien_xu_ly(tin_hieu_goc, fs)
    bien_do, N = tinh_fft(tin_hieu)
    tan_so_truc = np.fft.fftfreq(N, d=1/fs)[: N // 2]

    plt.figure(figsize=(10, 4))
    plt.plot(tan_so_truc, bien_do, color='tomato', linewidth=0.8)
    for f, mau in [(2000,'blue'), (3000,'green'), (4000,'orange'), (5000,'purple')]:
        k = tim_bin(f, fs, N)
        plt.axvline(x=f, linestyle='--', linewidth=1, color=mau, label=f'{f}Hz→bin{k}')
    plt.title(f'[SAI] {ten}  |  Nhãn thật: {nhan_that}  →  Dự đoán: {nhan_du_doan}',
              fontsize=11, color='red')
    plt.xlabel('Tần số (Hz)')
    plt.ylabel('Biên độ')
    plt.xlim(0, 7000)
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    ten_luu = f"sai_{nhan_that}_{ten.replace('.wav','')}.png"
    plt.savefig(ten_luu, dpi=100, bbox_inches='tight')
    plt.close()
    return ten_luu


# ============================================================
# MAIN
# ============================================================
def main():
    print("=" * 60)
    print("TEST RANDOM FOREST - IMPROVED v2 (12 ĐẶC TRƯNG FFT)")
    print("=" * 60)

    # --- Kiểm tra file model và scaler ---
    for fname in [MODEL_FILE, SCALER_FILE]:
        if not os.path.exists(fname):
            print(f"\nLỖI: Không tìm thấy '{fname}'! Hãy chạy Code_Training_Improved.py trước.")
            return

    # --- Kiểm tra thư mục ---
    for d, nhan in [(FOUR_DIR, 'FOUR'), (FIVE_DIR, 'FIVE')]:
        if not os.path.exists(d):
            print(f"\nLỖI: Thư mục '{d}' không tồn tại!")
            return

    # --- Lấy danh sách file ---
    four_files = sorted([f for f in os.listdir(FOUR_DIR) if f.endswith('.wav')])
    five_files = sorted([f for f in os.listdir(FIVE_DIR) if f.endswith('.wav')])

    print(f"\nFOUR: {len(four_files)} file")
    print(f"FIVE: {len(five_files)} file")

    if not four_files and not five_files:
        print("\nLỖI: Không có file WAV nào để test!")
        return

    # --- Load model và scaler ---
    rf     = joblib.load(MODEL_FILE)
    scaler = joblib.load(SCALER_FILE)
    print(f"\nĐã load: {MODEL_FILE}")
    print(f"Đã load: {SCALER_FILE}")

    # --- Test ---
    y_true, y_pred = [], []
    sai_four, sai_five = [], []
    fs_mau = None   # lưu fs để vẽ sau

    def test_mot_lop(files, folder, nhan_that):
        nonlocal fs_mau
        dung = 0
        for ten in files:
            duong_dan = os.path.join(folder, ten)
            try:
                tin_hieu, fs = doc_wav(duong_dan)
                fs_mau = fs
                feat = trich_dac_trung(tin_hieu, fs)
                if len(feat) != SO_DAC_TRUNG:
                    print(f"  Bỏ qua {ten}: chỉ trích được {len(feat)} đặc trưng (cần {SO_DAC_TRUNG})")
                    continue
                feat_scaled = scaler.transform([feat])
                kq = rf.predict(feat_scaled)[0]
                y_true.append(nhan_that)
                y_pred.append(kq)
                if kq == nhan_that:
                    dung += 1
                    print(f"  ✓ Đúng : {ten}")
                else:
                    (sai_four if nhan_that == 'FOUR' else sai_five).append((duong_dan, nhan_that, kq, fs))
                    print(f"  ✗ SAI  : {ten}  →  dự đoán {kq}")
            except Exception as e:
                print(f"  Bỏ qua {ten}: {e}")
        return dung

    print("\n--- TEST FOUR ---")
    dung_four = test_mot_lop(four_files, FOUR_DIR, 'FOUR')

    print("\n--- TEST FIVE ---")
    dung_five = test_mot_lop(five_files, FIVE_DIR, 'FIVE')

    # --- Kết quả tổng hợp ---
    print("\n" + "=" * 60)
    print("KẾT QUẢ TEST")
    print("=" * 60)

    tong = len(y_true)
    if tong == 0:
        print("Không có mẫu nào được test thành công.")
        return

    acc_four = dung_four / len(four_files) * 100 if four_files else 0
    acc_five = dung_five / len(five_files) * 100 if five_files else 0
    acc_tong = (dung_four + dung_five) / tong * 100

    print(f"  FOUR : {dung_four}/{len(four_files)} = {acc_four:.1f}%")
    print(f"  FIVE : {dung_five}/{len(five_files)} = {acc_five:.1f}%")
    print(f"  TỔNG : {dung_four+dung_five}/{tong} = {acc_tong:.2f}%")

    # Classification report chi tiết
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=['FOUR', 'FIVE']))

    # --- Vẽ confusion matrix ---
    ve_confusion_matrix(y_true, y_pred)

    # --- In danh sách file bị sai ---
    if sai_four or sai_five:
        print("\n" + "=" * 60)
        print("DANH SÁCH FILE BỊ SAI:")
        print("=" * 60)
        if sai_four:
            print(f"\nFOUR bị nhầm thành FIVE ({len(sai_four)} file):")
            for duong_dan, nhan_that, kq, fs in sai_four[:5]:
                ten = os.path.basename(duong_dan)
                print(f"  - {ten}")
                ve_fft_sai(duong_dan, nhan_that, kq, fs)
            if len(sai_four) > 5:
                print(f"  ... và {len(sai_four)-5} file khác")
        if sai_five:
            print(f"\nFIVE bị nhầm thành FOUR ({len(sai_five)} file):")
            for duong_dan, nhan_that, kq, fs in sai_five[:5]:
                ten = os.path.basename(duong_dan)
                print(f"  - {ten}")
                ve_fft_sai(duong_dan, nhan_that, kq, fs)
            if len(sai_five) > 5:
                print(f"  ... và {len(sai_five)-5} file khác")

    print("\n" + "=" * 60)
    print("TEST HOÀN TẤT!")
    print("=" * 60)


if __name__ == "__main__":
    main()