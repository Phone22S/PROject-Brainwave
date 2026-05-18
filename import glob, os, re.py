import glob, os, re
import pandas as pd
import numpy as np
from scipy.signal import butter, iirnotch, lfilter

print("--- เริ่มต้นการสกัดข้อมูล (Feature Extraction) ---")

fs = 250
target_sec = 90
window_sec = 5    # ใช้ 15 วินาที เพื่อให้ AI มีจำนวน Data ที่เหมาะสมและไม่แกว่งเกินไป

mapping = {
     "neutral": [1, 0, 0, 0],
     "fear":    [0, 1, 0, 0],
     "sad":     [0, 0, 1, 0],
     "happy":   [0, 0, 0, 1]
}

# ชี้ Path ไปที่โฟลเดอร์ '4' ที่คุณอัปโหลดไว้บน Colab
base_folder = "/content/4"
subfolders = ["train", "val", "test"]

b_notch, a_notch = iirnotch(50, 30, fs)
b_bp, a_bp = butter(4, [1/(fs/2), 40/(fs/2)], btype='band')

def get_band_power(freqs, psd, low, high):
    mask = (freqs >= low) & (freqs <= high)
    return np.trapezoid(psd[mask], freqs[mask])

eeg_columns = ['EEG 1', 'EEG 2', 'EEG 3', 'EEG 4', 'EEG 5', 'EEG 6', 'EEG 7', 'EEG 8']
window_size = window_sec * fs
required_samples = int(target_sec * fs)

ml_data = []

def get_emotion_from_filename(filepath):
    return re.sub(r'\d+', '', os.path.splitext(os.path.basename(filepath))[0])

for split_name in subfolders:
    folder_path = os.path.join(base_folder, split_name, "*.csv")
    file_paths = sorted(glob.glob(folder_path))

    if not file_paths:
        print(f" ไม่พบไฟล์ในโฟลเดอร์ {split_name} โปรดเช็คการอัปโหลดไฟล์")
        continue

    for path in file_paths:
        current_label = get_emotion_from_filename(path)
        if current_label not in mapping: continue

        df_cut = pd.read_csv(path).iloc[:required_samples]
        for i in range(len(df_cut) // window_size):
            row = {'File': os.path.basename(path), 'Window': i + 1, 'Split': split_name, 'Emotion': current_label}
            for ch in eeg_columns:
                seg = df_cut[ch].values[i * window_size : (i + 1) * window_size]
                clean_sig = lfilter(b_bp, a_bp, lfilter(b_notch, a_notch, seg))

                row[f'{ch}_Mean'] = np.mean(clean_sig)
                row[f'{ch}_SD'] = np.std(clean_sig)
                row[f'{ch}_RMS'] = np.sqrt(np.mean(clean_sig ** 2))
                row[f'{ch}_ZCR'] = np.sum(np.diff(np.signbit(clean_sig)) != 0)

                xf = np.fft.rfft(clean_sig)
                frq = np.fft.rfftfreq(len(clean_sig), 1/fs)
                psd = (np.abs(xf) ** 2) / (fs * len(clean_sig))

                row[f'{ch}_Delta'] = get_band_power(frq, psd, 1.5, 4)
                row[f'{ch}_Theta'] = get_band_power(frq, psd, 4, 8)
                row[f'{ch}_Alpha'] = get_band_power(frq, psd, 8, 13)
                row[f'{ch}_Beta'] = get_band_power(frq, psd, 13, 30)
                row[f'{ch}_Gamma'] = get_band_power(frq, psd, 30, 40)

            ml_data.append(row)

df_all = pd.DataFrame(ml_data)
for split_name in subfolders:
    df_split = df_all[df_all['Split'] == split_name]
    df_split.to_csv(f'eeg_features_{split_name}.csv', index=False)
    print(f" บันทึก eeg_features_{split_name}.csv: {len(df_split)} แถว")

print("--- สกัดข้อมูลเสร็จสมบูรณ์! ---")

# ==========================================
# โค้ดฉบับกู้คืน 70% (รองรับไฟล์จากโค้ดสกัดข้อมูล)
# ==========================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

warnings.filterwarnings('ignore')

print("--- ขั้นตอนที่ 1: โหลดข้อมูลที่เพิ่งสกัดเสร็จ (จากหน้าหลัก Colab) ---")
try:
    # ดึงไฟล์ 3 ตัวที่เกิดจากโค้ดสกัดข้อมูล
    df_train = pd.read_csv('/content/eeg_features_train.csv')
    df_val = pd.read_csv('/content/eeg_features_val.csv')
    df_test = pd.read_csv('/content/eeg_features_test.csv')
    print("-> โหลดไฟล์ Train/Val/Test สำเร็จ!")
except FileNotFoundError:
    raise Exception(" หาไฟล์ไม่พบ โปรดตรวจสอบว่ารันโค้ดสกัดข้อมูล (Feature Extraction) เสร็จแล้ว")

# รวมไฟล์ทั้งหมดเข้าด้วยกันเพื่อนำมาจัดสรรใหม่
df_all = pd.concat([df_train, df_val, df_test], ignore_index=True)

# คัดกรองคอลัมน์ที่ไม่จำเป็นทิ้ง
exclude_cols = ['File', 'Window', 'Split', 'Emotion', 'neutral', 'fear', 'sad', 'happy']
feature_cols = [c for c in df_all.columns if c not in exclude_cols]

X = df_all[feature_cols]
le = LabelEncoder()
y = le.fit_transform(df_all['Emotion'])
class_names = list(le.classes_)
label_map = {i: c for i, c in enumerate(le.classes_)}

print("--- ขั้นตอนที่ 2: แบ่งข้อมูลแบบ 80/20 และปรับสเกล ---")
# แบ่งข้อมูล 80% สำหรับเทรน 20% สำหรับทดสอบ
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

# ปรับสเกลด้วย MinMaxScaler
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print(f"-> จำนวนข้อมูลฝึกสอน (Train): {len(X_train)} แถว | ทดสอบ (Test): {len(X_test)} แถว\n")

print("--- ขั้นตอนที่ 3: จูนเครื่องยนต์ Random Forest รีดประสิทธิภาพ ---")
param_grid = {
    'n_estimators': [200, 400, 600],
    'max_depth': [8, 12, 15],
    'min_samples_split': [2, 4],
    'class_weight': ['balanced', 'balanced_subsample']
}

grid_search = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42, n_jobs=-1),
    param_grid=param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)

grid_search.fit(X_train_scaled, y_train)
best_rf = grid_search.best_estimator_
print(f" ค้นหาพารามิเตอร์สำเร็จ!\n")

print("--- ขั้นตอนที่ 4: ประเมินผล (Test Set) ---")
y_test_pred = best_rf.predict(X_test_scaled)
test_accuracy = accuracy_score(y_test, y_test_pred)

print("=" * 50)
print(f" THE ULTIMATE TEST ACCURACY: {test_accuracy:.4%} ")
print("=" * 50)
print("\n[ Classification Report ]")
print(classification_report(y_test, y_test_pred, target_names=class_names))

# วาดกราฟ Confusion Matrix
labels_order = sorted(np.unique(np.concatenate([y_test, y_test_pred])))
cm = confusion_matrix(y_test, y_test_pred, labels=labels_order)
cm_labels = [label_map[c] for c in labels_order]

fig, ax = plt.subplots(figsize=(7, 6))
cax = ax.imshow(cm, cmap='Oranges')
plt.colorbar(cax)
ax.set_xticks(range(len(cm_labels)))
ax.set_yticks(range(len(cm_labels)))
ax.set_xticklabels(cm_labels, fontsize=12)
ax.set_yticklabels(cm_labels, fontsize=12)
ax.set_xlabel('Predicted Emotion', fontsize=12, fontweight='bold')
ax.set_ylabel('Actual Emotion', fontsize=12, fontweight='bold')

for i in range(len(cm_labels)):
    for j in range(len(cm_labels)):
        color = "white" if cm[i, j] > cm.max() / 2 else "black"
        ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=14, color=color, fontweight='bold')

plt.title(f'Optimized RF Confusion Matrix\nAccuracy: {test_accuracy:.2%}', fontsize=14, pad=15)
plt.tight_layout()
plt.show()