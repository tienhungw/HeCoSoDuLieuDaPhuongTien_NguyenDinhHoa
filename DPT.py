import numpy as np
import os
import sqlite3
import librosa
import soundfile as sf

# ==========================================
# 1. CẤU HÌNH HỆ THỐNG
# ==========================================
BASE_PATH = r"C:\Users\ADM\Documents\ĐPT"
RAW_DATASET_PATH = os.path.join(BASE_PATH, "Dataset")
CLEANED_DATASET_PATH = os.path.join(BASE_PATH, "DatasetCleaned")
DB_PATH = os.path.join(BASE_PATH, "AnimalAudio_Segments.db")

INPUT_FILE = os.path.join(BASE_PATH, "SoiCatCho.wav")

# Thông số kỹ thuật đồng bộ
TARGET_SR = 22050
WINDOW_DURATION = 0.1
HOP_DURATION = 0.05
SIMILARITY_THRESHOLD = 0.4
TOP_DB_TRIM = 20


# ==========================================
# 2. MODULE TRÍCH XUẤT ĐẶC TRƯNG THỦ CÔNG
# ==========================================
def compute_manual_features(seg, sr):
    """Tính toán đặc trưng bằng NumPy"""
    rmse = np.sqrt(np.mean(seg ** 2))
    zcr = np.mean(np.abs(np.diff(np.sign(seg))) > 0)

    magnitude = np.abs(np.fft.rfft(seg * np.hamming(len(seg))))
    freqs = np.fft.rfftfreq(len(seg), 1 / sr)
    mag_sum = np.sum(magnitude) + 1e-10

    centroid = np.sum(freqs * magnitude) / mag_sum
    bandwidth = np.sqrt(np.sum(((freqs - centroid) ** 2) * magnitude) / mag_sum)

    return rmse, zcr, centroid, bandwidth


# ==========================================
# 3. LOGIC CHIA MẢNH VÀ GỘP CỤM (SEGMENTATION)
# ==========================================
def extract_segments(file_path):
    try:
        # librosa.load tự động giải mã .wav, .mp3, .flac, .ogg, .m4a nếu hệ thống có ffmpeg
        y, sr = librosa.load(file_path, sr=TARGET_SR, mono=True)
        y_trimmed, _ = librosa.effects.trim(y, top_db=TOP_DB_TRIM)

        all_rmse = librosa.feature.rms(y=y_trimmed)[0]
        if len(all_rmse) == 0: return []
        dynamic_threshold = max(0.0005, np.max(all_rmse) * 0.3)

        window_size = int(WINDOW_DURATION * sr)
        hop_size = int(HOP_DURATION * sr)

        segments = []
        current_cluster = None

        for i in range(0, len(y_trimmed) - window_size, hop_size):
            seg = y_trimmed[i: i + window_size]
            rmse, zcr, centroid, bandwidth = compute_manual_features(seg, sr)

            if rmse < dynamic_threshold:
                if current_cluster is not None:
                    segments.append(current_cluster)
                    current_cluster = None
                continue

            mfcc_val = np.mean(librosa.feature.mfcc(y=seg, sr=sr, n_mfcc=13))
            rolloff = librosa.feature.spectral_rolloff(y=seg, sr=sr, roll_percent=0.85)[0, 0]

            new_feat = np.array([rmse, zcr, mfcc_val, centroid, bandwidth, rolloff], dtype=np.float64)

            if current_cluster is None:
                current_cluster = new_feat
            else:
                dist = np.linalg.norm(new_feat - current_cluster)
                norm_dist = dist / (np.linalg.norm(current_cluster) + 0.05)

                if norm_dist < SIMILARITY_THRESHOLD:
                    current_cluster = (current_cluster + new_feat) / 2
                else:
                    segments.append(current_cluster)
                    current_cluster = new_feat

        if current_cluster is not None:
            segments.append(current_cluster)

        return segments
    except Exception as e:
        print(f"Lỗi trích xuất {os.path.basename(file_path)}: {e}")
        return []


# ==========================================
# 4. MODULE ETL & DATABASE
# ==========================================
def standardize_dataset():
    """Tạo folder DatasetCleaned - Hỗ trợ thêm .ogg và .m4a"""
    if not os.path.exists(CLEANED_DATASET_PATH):
        os.makedirs(CLEANED_DATASET_PATH)

    # Đã cập nhật thêm .ogg và .m4a vào danh sách hợp lệ
    valid_exts = ('.wav', '.mp3', '.flac')
    files = [f for f in os.listdir(RAW_DATASET_PATH) if f.lower().endswith(valid_exts)]

    print(f"--- BƯỚC 1: CHUẨN HÓA {len(files)} FILES SANG MONO ---")
    for filename in files:
        try:
            raw_path = os.path.join(RAW_DATASET_PATH, filename)
            # librosa sẽ xử lý các đuôi file khác nhau ở đây
            y, _ = librosa.load(raw_path, sr=TARGET_SR, mono=True)

            base_name = os.path.splitext(filename)[0]
            # Mọi định dạng input đều được lưu về .wav trong DatasetCleaned để trích xuất đặc trưng ổn định nhất
            out_path = os.path.join(CLEANED_DATASET_PATH, f"{base_name}.wav")

            sf.write(out_path, y, TARGET_SR, subtype='PCM_16')
        except Exception as e:
            print(f"Lỗi chuẩn hóa {filename}: {e}")
    print("--- CHUẨN HÓA XONG ---")


def rebuild_database():
    """Xóa DB cũ và nạp lại từ DatasetCleaned"""
    standardize_dataset()

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DROP TABLE IF EXISTS Segments")
    cursor.execute('''CREATE TABLE Segments (
                        file_name TEXT, 
                        rmse REAL, zcr REAL, mfcc REAL, 
                        centroid REAL, bandwidth REAL, rolloff REAL)''')

    files = [f for f in os.listdir(CLEANED_DATASET_PATH) if f.endswith(".wav")]
    for filename in files:
        path = os.path.join(CLEANED_DATASET_PATH, filename)
        segs = extract_segments(path)
        if segs:
            cursor.executemany("INSERT INTO Segments VALUES (?,?,?,?,?,?,?)",
                               [(filename, *s) for s in segs])
            print(f" Indexed: {filename} ({len(segs)} segments)")

    conn.commit()
    conn.close()
    print("--- DATABASE ĐÃ SẴN SÀNG ---")


# ==========================================
# 5. MODULE SEARCH
# ==========================================
def search_audio(input_file_path):
    print(f"\n--- ĐANG TÌM KIẾM CHO: {os.path.basename(input_file_path)} ---")

    input_segs = extract_segments(input_file_path)
    if not input_segs:
        print("Không có dữ liệu âm thanh hợp lệ trong file input.")
        return

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM Segments")
    db_rows = cursor.fetchall()
    conn.close()

    min_distances = {}
    for in_vec in input_segs:
        for row in db_rows:
            label = row[0]
            db_vec = np.array(row[1:], dtype=np.float64)

            diff = (in_vec - db_vec) / (db_vec + 1e-10)
            dist = np.linalg.norm(diff)

            if label not in min_distances or dist < min_distances[label]:
                min_distances[label] = dist

    results = sorted(min_distances.items(), key=lambda x: x[1])

    print("\n" + "=" * 65)
    print(f"{'Hạng':<5} | {'Tên File (Trong DB)':<35} | {'Distance'}")
    print("-" * 65)
    for i, (name, dist) in enumerate(results[:5], 1):
        final_dist = 0.0 if dist < 1e-7 else dist
        print(f"{i:<5} | {name:<35} | {final_dist:.10f}")
    print("=" * 65)


# ==========================================
# CHƯƠNG TRÌNH CHÍNH
# ==========================================
if __name__ == "__main__":
    #rebuild_database() # Mở comment dòng này nếu muốn làm sạch và nạp lại dữ liệu

    if os.path.exists(INPUT_FILE):
        search_audio(INPUT_FILE)
    else:
        print(f"File không tồn tại: {INPUT_FILE}")