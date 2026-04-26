"""
CODE TRAINING - IMPROVED v2
Nhận dạng từ "FOUR" và "FIVE" dựa trên FFT
Cải tiến v2: thêm 3 đặc trưng mới (spectral centroid, tỉ lệ năng lượng rất thấp tần, peak frequency)
             => tổng 12 đặc trưng FFT
"""

import os
import numpy as np
import wave
import joblib
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from scipy.signal import savgol_filter


# ============================================================
# CÁC THAM SỐ CÓ THỂ ĐIỀU CHỈNH
# ============================================================
FOUR_FOLDER  = "D:/FFT/Database/Training/WAV/four/"
FIVE_FOLDER  = "D:/FFT/Database/Training/WAV/five/"
MODEL_FILE   = "rf_model_improved.pkl"
SCALER_FILE  = "scaler.pkl"
N_ESTIMATORS = 300
MAX_DEPTH    = 20
CV_FOLDS     = 5


# ============================================================
# ĐỌC FILE WAV
# ============================================================
def doc_file_wav(file_path):
    """Đọc file WAV, chuẩn hóa về [-1, 1], chuyển về mono."""
    with wave.open(file_path, 'rb') as wav:
        kenh      = wav.getnchannels()
        bytes_mau = wav.getsampwidth()
        fs        = wav.getframerate()
        so_mau    = wav.getnframes()
        data      = wav.readframes(so_mau)

    # Chỉ hỗ trợ 16-bit (bytes_mau == 2)
    tin_hieu = np.frombuffer(data, dtype=np.int16).astype(np.float64)
    tin_hieu /= 32768.0

    if kenh == 2:
        tin_hieu = tin_hieu.reshape(-1, 2).mean(axis=1)

    return tin_hieu, fs


# ============================================================
# TIỀN XỬ LÝ (DÙNG CHUNG TRAIN VÀ TEST)
# ============================================================
def tien_xu_ly(tin_hieu, fs):
    """
    Làm mượt tín hiệu bằng Savitzky-Golay filter.
    Hàm này PHẢI được dùng ở cả train lẫn test để đặc trưng nhất quán.
    """
    if len(tin_hieu) > 50:
        try:
            tin_hieu = savgol_filter(tin_hieu, window_length=11, polyorder=3)
        except Exception:
            pass
    return tin_hieu


# ============================================================
# FFT VÀ TÍNH BIN
# ============================================================
def tim_bin(tan_so, fs, N):
    """
    Tính index bin FFT tương ứng với tần số analog.
    Công thức: k = round(f * N / fs)
    - f  : tần số analog (Hz)
    - N  : số điểm FFT (= độ dài tín hiệu)
    - fs : tần số lấy mẫu (Hz)
    => Độ phân giải tần số: Δf = fs / N (Hz/bin)
    """
    return round(N * tan_so / fs)


def tinh_fft(tin_hieu):
    """Tính FFT, trả về biên độ một phía (0 .. fs/2)."""
    N        = len(tin_hieu)
    fft_vals = np.fft.fft(tin_hieu)
    bien_do  = np.abs(fft_vals)[: N // 2]
    return bien_do, N


# ============================================================
# TRÍCH ĐẶC TRƯNG (12 ĐẶC TRƯNG TỪ FFT)
# ============================================================
# Tên các đặc trưng (dùng cho feature importance)
TEN_DAC_TRUNG = [
    # --- 9 đặc trưng gốc ---
    "E(0-2k)/E(2k-4k)",     # 1
    "E(0-3k)/E(3k-5k)",     # 2
    "E(0-4k)/E(4k-6k)",     # 3
    "E(2.5k-3.5k)",         # 4
    "E(3.5k-4.5k)",         # 5
    "E(1k-2k)",             # 6
    "E(0-1k)/E(1k-3k)",     # 7
    "E(3k-4k)",             # 8
    "E(2k-3k)/E(3k-5k)",    # 9
    # --- 3 đặc trưng mới ---
    "SpectralCentroid(Hz)",  # 10: tần số trọng tâm phổ
    "E(0-500)/E_total",      # 11: tỉ lệ năng lượng rất thấp tần
    "PeakFrequency(Hz)",     # 12: tần số có biên độ lớn nhất
]
SO_DAC_TRUNG = len(TEN_DAC_TRUNG)   # = 12


def trich_dac_trung(tin_hieu, fs):
    """
    Trích 12 đặc trưng từ phổ FFT.
    Tất cả đặc trưng đều tính trực tiếp trên biên độ FFT.

    Bin index tương ứng tần số f: k = round(f * N / fs)

    --- 9 đặc trưng gốc ---
    Tỉ lệ năng lượng E(dải thấp)/E(dải cao): giá trị lớn => năng lượng thấp tần cao
    Năng lượng dải: tổng biên độ FFT trong khoảng [f1, f2]

    --- 3 đặc trưng bổ sung (giải quyết nhầm FIVE→FOUR) ---
    10. Spectral Centroid: tần số trung bình có trọng số biên độ
        => FIVE thường cao hơn FOUR vì âm /f/ tạo năng lượng cao tần
    11. Tỉ lệ E(0-500Hz) / E_total: các file bị nhầm có năng lượng
        cực lớn ở dưới 500 Hz => đặc trưng này giúp phát hiện
    12. Peak Frequency: tần số có biên độ FFT lớn nhất
        => phân biệt rõ khi phổ của FIVE có đỉnh cao hơn FOUR
    """
    tin_hieu = tien_xu_ly(tin_hieu, fs)   # tiền xử lý nhất quán
    bien_do, N = tinh_fft(tin_hieu)
    tan_so_truc = np.fft.fftfreq(N, d=1.0/fs)[: N // 2]

    def nang_luong(f1, f2):
        k1 = tim_bin(f1, fs, N)
        k2 = tim_bin(f2, fs, N)
        if k2 >= len(bien_do):
            return None
        return np.sum(bien_do[k1:k2])

    def ti_le_vung(f_low_hi, f_hi_hi):
        """E(0..f_low_hi) / E(f_low_hi..f_hi_hi)"""
        k_mid = tim_bin(f_low_hi, fs, N)
        k_hi  = tim_bin(f_hi_hi,  fs, N)
        if k_hi >= len(bien_do):
            return None
        e1 = np.sum(bien_do[1 : k_mid])
        e2 = np.sum(bien_do[k_mid : k_hi])
        return e1 / (e2 + 1e-6)

    dac_trung = []

    # 1. Tỉ lệ E(0-2000) / E(2000-4000)
    v = ti_le_vung(2000, 4000)
    if v is not None: dac_trung.append(v)

    # 2. Tỉ lệ E(0-3000) / E(3000-5000)
    v = ti_le_vung(3000, 5000)
    if v is not None: dac_trung.append(v)

    # 3. Tỉ lệ E(0-4000) / E(4000-6000)
    v = ti_le_vung(4000, 6000)
    if v is not None: dac_trung.append(v)

    # 4. Năng lượng dải 2500-3500 Hz
    v = nang_luong(2500, 3500)
    if v is not None: dac_trung.append(v)

    # 5. Năng lượng dải 3500-4500 Hz
    v = nang_luong(3500, 4500)
    if v is not None: dac_trung.append(v)

    # 6. Năng lượng dải 1000-2000 Hz
    v = nang_luong(1000, 2000)
    if v is not None: dac_trung.append(v)

    # 7. Tỉ lệ E(0-1000) / E(1000-3000)
    k1 = tim_bin(1000, fs, N)
    k2 = tim_bin(3000, fs, N)
    if k2 < len(bien_do):
        e1 = np.sum(bien_do[1:k1])
        e2 = np.sum(bien_do[k1:k2])
        dac_trung.append(e1 / (e2 + 1e-6))

    # 8. Năng lượng dải 3000-4000 Hz
    v = nang_luong(3000, 4000)
    if v is not None: dac_trung.append(v)

    # 9. Tỉ lệ E(2000-3000) / E(3000-5000)
    k1 = tim_bin(2000, fs, N)
    k2 = tim_bin(3000, fs, N)
    k3 = tim_bin(5000, fs, N)
    if k3 < len(bien_do):
        e1 = np.sum(bien_do[k1:k2])
        e2 = np.sum(bien_do[k2:k3])
        dac_trung.append(e1 / (e2 + 1e-6))

    # ----------------------------------------------------------
    # 10. Spectral Centroid (Hz)
    #     = Σ(f[k] * |X[k]|) / Σ(|X[k]|)
    #     Phản ánh "trọng tâm" tần số của tín hiệu.
    #     FIVE có âm /f/ → nhiều năng lượng cao tần → centroid cao hơn FOUR.
    tong_bien_do = np.sum(bien_do) + 1e-6
    centroid = np.sum(tan_so_truc * bien_do) / tong_bien_do
    dac_trung.append(centroid)

    # ----------------------------------------------------------
    # 11. Tỉ lệ E(0-500 Hz) / E_total
    #     Các file FIVE bị nhầm có phổ cực thấp tần (< 500 Hz chiếm gần hết).
    #     Đặc trưng này giúp model nhận ra các file "bất thường" đó.
    k_500 = tim_bin(500, fs, N)
    e_rat_thap = np.sum(bien_do[1:k_500])
    dac_trung.append(e_rat_thap / tong_bien_do)

    # ----------------------------------------------------------
    # 12. Peak Frequency (Hz)
    #     Tần số tương ứng với bin có biên độ FFT lớn nhất.
    #     Công thức: f_peak = k_peak * fs / N
    #     Bỏ qua bin 0 (DC component) bằng cách tìm từ bin 1 trở đi.
    k_peak = np.argmax(bien_do[1:]) + 1   # +1 vì bỏ bin 0
    f_peak = k_peak * fs / N
    dac_trung.append(f_peak)

    return dac_trung


# ============================================================
# VISUALIZE FFT BIN (MINH HỌA YÊU CẦU ĐỀ BÀI)
# ============================================================
def visualize_fft_bins(tin_hieu, fs, nhan, ten_file=""):
    """
    Vẽ phổ FFT và đánh dấu các bin tương ứng với tần số đặc trưng.
    Đây là phần minh họa yêu cầu của đề bài:
      'thực hành tính toán bin nào của FFT tương ứng với tần số analog cho trước'
    """
    tin_hieu = tien_xu_ly(tin_hieu, fs)
    bien_do, N = tinh_fft(tin_hieu)
    tan_so_truc = np.fft.fftfreq(N, d=1/fs)[: N // 2]

    # Các tần số đặc trưng cần đánh dấu
    tan_so_danh_dau = [1000, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 6000]
    mau_sac = plt.cm.tab10(np.linspace(0, 1, len(tan_so_danh_dau)))

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    tieu_de = f"Phổ FFT - [{nhan}]" + (f"  ({ten_file})" if ten_file else "")
    fig.suptitle(tieu_de, fontsize=13, fontweight='bold')

    # --- Trục trên: toàn bộ phổ ---
    axes[0].plot(tan_so_truc, bien_do, color='steelblue', linewidth=0.8, label='Biên độ FFT')
    for i, f in enumerate(tan_so_danh_dau):
        k = tim_bin(f, fs, N)
        if k < len(bien_do):
            axes[0].axvline(x=f, color=mau_sac[i], linestyle='--', linewidth=1.2,
                            label=f'f={f}Hz → bin {k}')
    axes[0].set_xlabel('Tần số (Hz)')
    axes[0].set_ylabel('Biên độ')
    axes[0].set_title('Toàn bộ phổ (0 – fs/2)')
    axes[0].legend(fontsize=7, ncol=3, loc='upper right')
    axes[0].set_xlim(0, fs / 2)
    axes[0].grid(True, alpha=0.3)

    # --- Trục dưới: zoom 0-7000 Hz ---
    axes[1].plot(tan_so_truc, bien_do, color='steelblue', linewidth=0.8)
    for i, f in enumerate(tan_so_danh_dau):
        k = tim_bin(f, fs, N)
        if k < len(bien_do):
            axes[1].axvline(x=f, color=mau_sac[i], linestyle='--', linewidth=1.2)
            axes[1].text(f, bien_do.max() * 0.85, f'bin\n{k}',
                         fontsize=7, ha='center', color=mau_sac[i])
    axes[1].set_xlabel('Tần số (Hz)')
    axes[1].set_ylabel('Biên độ')
    axes[1].set_title('Zoom 0 – 7000 Hz (vùng đặc trưng)')
    axes[1].set_xlim(0, 7000)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    ten_luu = f"fft_bins_{nhan}_{ten_file.replace('.wav','')}.png" if ten_file else f"fft_bins_{nhan}.png"
    plt.savefig(ten_luu, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  => Đã lưu hình: {ten_luu}")


def in_bang_bin(fs, N_vi_du=16000):
    """In bảng tần số → bin index để sinh viên tham khảo."""
    print("\n" + "=" * 55)
    print(f"BẢNG FFT BIN (N={N_vi_du}, fs={fs} Hz)")
    print(f"Độ phân giải tần số: Δf = fs/N = {fs}/{N_vi_du} = {fs/N_vi_du:.4f} Hz/bin")
    print("=" * 55)
    print(f"  {'Tần số (Hz)':>14} | {'Bin index k':>12} | {'Tần số thực (Hz)':>16}")
    print("-" * 55)
    for f in [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 6000]:
        k = tim_bin(f, fs, N_vi_du)
        f_thuc = k * fs / N_vi_du
        print(f"  {f:>14} | {k:>12} | {f_thuc:>16.2f}")
    print("=" * 55)


# ============================================================
# MAIN
# ============================================================
def main():
    print("=" * 60)
    print("TRAIN RANDOM FOREST - IMPROVED v2 (12 ĐẶC TRƯNG FFT)")
    print("=" * 60)

    # --- Kiểm tra thư mục ---
    for folder, nhan in [(FOUR_FOLDER, 'FOUR'), (FIVE_FOLDER, 'FIVE')]:
        if not os.path.exists(folder):
            print(f"\nLỖI: Thư mục '{folder}' không tồn tại!")
            return

    four_files = [os.path.join(FOUR_FOLDER, f)
                  for f in os.listdir(FOUR_FOLDER) if f.endswith('.wav')]
    five_files = [os.path.join(FIVE_FOLDER, f)
                  for f in os.listdir(FIVE_FOLDER) if f.endswith('.wav')]

    print(f"\nFOUR: {len(four_files)} file")
    print(f"FIVE: {len(five_files)} file")

    # --- Cân bằng số mẫu ---
    so_file = min(len(four_files), len(five_files))
    four_files = four_files[:so_file]
    five_files = five_files[:so_file]
    print(f"Sau cân bằng: FOUR={len(four_files)}, FIVE={len(five_files)}")

    # --- Trích đặc trưng ---
    print(f"\nĐang trích đặc trưng FFT ({SO_DAC_TRUNG} features)...")
    X, y = [], []
    loi = 0

    for nhan, files in [('FOUR', four_files), ('FIVE', five_files)]:
        for f in files:
            try:
                tin_hieu, fs = doc_file_wav(f)
                feat = trich_dac_trung(tin_hieu, fs)
                if len(feat) == SO_DAC_TRUNG:
                    X.append(feat)
                    y.append(nhan)
                else:
                    loi += 1
            except Exception as e:
                print(f"  Bỏ qua {f}: {e}")
                loi += 1

    if loi:
        print(f"  Bỏ qua {loi} file bị lỗi hoặc thiếu đặc trưng.")

    X = np.array(X)
    print(f"\nSố đặc trưng  : {X.shape[1]}")
    print(f"Tổng số mẫu   : {X.shape[0]}")

    # --- Minh họa FFT bin cho 1 mẫu mỗi lớp ---
    print("\nVẽ phổ FFT minh họa...")
    for nhan, folder in [('FOUR', FOUR_FOLDER), ('FIVE', FIVE_FOLDER)]:
        wavs = [f for f in os.listdir(folder) if f.endswith('.wav')]
        if wavs:
            tin_hieu, fs = doc_file_wav(os.path.join(folder, wavs[0]))
            visualize_fft_bins(tin_hieu, fs, nhan, wavs[0])

    # In bảng bin tham khảo (dùng fs của file cuối cùng đọc được)
    tin_hieu_mau, fs_mau = doc_file_wav(four_files[0])
    N_mau = len(tin_hieu_mau)
    in_bang_bin(fs_mau, N_mau)

    # --- Chuẩn hóa đặc trưng ---
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # --- Cross-validation (đánh giá thực sự) ---
    print(f"\nĐang chạy {CV_FOLDS}-fold cross-validation...")
    rf_cv = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        random_state=42,
        n_jobs=-1
    )
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)
    scores = cross_val_score(rf_cv, X_scaled, y, cv=cv, scoring='accuracy')
    print(f"\nKết quả Cross-Validation ({CV_FOLDS} folds):")
    for i, s in enumerate(scores, 1):
        print(f"  Fold {i}: {s*100:.2f}%")
    print(f"  => Trung bình: {scores.mean()*100:.2f}% ± {scores.std()*100:.2f}%")

    # --- Train toàn bộ dữ liệu ---
    print("\nĐang train mô hình cuối cùng trên toàn bộ tập train...")
    rf = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_scaled, y)

    # Accuracy trên tập train (chỉ để tham khảo)
    y_pred_train = rf.predict(X_scaled)
    acc_train = np.mean(np.array(y_pred_train) == np.array(y)) * 100
    print(f"Accuracy trên tập TRAIN (tham khảo): {acc_train:.2f}%")
    print("(Dùng kết quả Cross-Validation để đánh giá thực tế)")

    # --- Lưu model và scaler ---
    joblib.dump(rf, MODEL_FILE)
    joblib.dump(scaler, SCALER_FILE)
    print(f"\nĐã lưu model  : {MODEL_FILE}")
    print(f"Đã lưu scaler : {SCALER_FILE}")

    # --- Tầm quan trọng đặc trưng ---
    importances = rf.feature_importances_
    idx = np.argsort(importances)[::-1]
    print("\nTầm quan trọng đặc trưng (Feature Importance):")
    for rank, i in enumerate(idx, 1):
        print(f"  {rank:>2}. {TEN_DAC_TRUNG[i]:<25} : {importances[i]*100:.2f}%")

    print("\n" + "=" * 60)
    print("TRAINING HOÀN TẤT!")
    print(f"  Số đặc trưng    : {SO_DAC_TRUNG}")
    print(f"  Cross-Val Accuracy: {scores.mean()*100:.2f}% ± {scores.std()*100:.2f}%")
    print("=" * 60)


if __name__ == "__main__":
    main()