"""
Speech Emotion Recognition - Data Preparation
Bước 1: Tải và chuẩn bị dataset RAVDESS và TESS
"""

import os
import shutil
import requests
import zipfile
from pathlib import Path
import pandas as pd
from tqdm import tqdm


class DatasetDownloader:
    def __init__(self, data_dir='data'):
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / 'raw'
        self.raw_dir.mkdir(parents=True, exist_ok=True)

    def download_file(self, url, filename):
        """Download file với progress bar"""
        filepath = self.raw_dir / filename

        if filepath.exists():
            print(f"✓ {filename} đã tồn tại")
            return filepath

        print(f"Đang tải {filename}...")
        response = requests.get(url, stream=True)
        total_size = int(response.headers.get('content-length', 0))

        with open(filepath, 'wb') as f, tqdm(
            total=total_size, unit='B', unit_scale=True
        ) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                pbar.update(len(chunk))

        return filepath

    def extract_zip(self, zip_path, extract_to):
        """Giải nén file zip"""
        print(f"Giải nén {zip_path.name}...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
        print("✓ Hoàn thành")


class RAVDESSParser:
    """
    RAVDESS Dataset Parser
    Filename format: 03-01-06-01-02-01-12.wav
    - Modality (01 = speech)
    - Vocal channel (01 = speech, 02 = song)
    - Emotion (01 = neutral, 02 = calm, 03 = happy, 04 = sad, 
               05 = angry, 06 = fearful, 07 = disgust, 08 = surprised)
    - Emotional intensity (01 = normal, 02 = strong)
    - Statement (01 = "Kids are talking by the door", 02 = "Dogs are sitting by the door")
    - Repetition (01 = 1st repetition, 02 = 2nd repetition)
    - Actor (01 to 24, odd = male, even = female)
    """

    EMOTION_MAPPING = {
        '01': 'neutral',
        '02': 'calm',
        '03': 'happy',
        '04': 'sad',
        '05': 'angry',
        '06': 'fearful',
        '07': 'disgust',
        '08': 'surprised'
    }

    @staticmethod
    def parse_filename(filename):
        """Parse thông tin từ tên file RAVDESS"""
        parts = filename.stem.split('-')

        if len(parts) != 7:
            return None

        emotion_code = parts[2]
        intensity = parts[3]
        actor = int(parts[6])

        return {
            'filename': str(filename),
            'emotion': RAVDESSParser.EMOTION_MAPPING.get(emotion_code, 'unknown'),
            'intensity': 'normal' if intensity == '01' else 'strong',
            'gender': 'male' if actor % 2 == 1 else 'female',
            'actor': actor,
            'source': 'RAVDESS'
        }


class TESSParser:
    """
    TESS Dataset Parser
    Filename format: YAF_dog_happy.wav
    - Speaker (YAF = younger female, OAF = older female)
    - Word
    - Emotion
    """

    @staticmethod
    def parse_filename(filename):
        """Parse thông tin từ tên file TESS"""
        parts = filename.stem.split('_')

        if len(parts) != 3:
            return None

        speaker = parts[0]
        emotion = parts[2].lower()

        # Chuẩn hóa tên emotion
        emotion_mapping = {
            'ps': 'surprised',
            'angry': 'angry',
            'disgust': 'disgust',
            'fear': 'fearful',
            'happy': 'happy',
            'neutral': 'neutral',
            'sad': 'sad'
        }

        return {
            'filename': str(filename),
            'emotion': emotion_mapping.get(emotion, emotion),
            'speaker': speaker,
            'gender': 'female',
            'source': 'TESS'
        }


def create_dataset_info():
    """Tạo file CSV chứa thông tin về dataset"""
    data_dir = Path('data/raw')

    all_data = []

    # Quét tất cả file .wav
    for audio_file in data_dir.rglob('*.wav'):
        # Thử parse RAVDESS
        info = RAVDESSParser.parse_filename(audio_file)

        # Nếu không phải RAVDESS, thử TESS
        if info is None:
            info = TESSParser.parse_filename(audio_file)

        if info is not None:
            all_data.append(info)

    # Tạo DataFrame
    df = pd.DataFrame(all_data)

    # Lưu file
    output_file = Path('data/dataset_info.csv')
    df.to_csv(output_file, index=False)

    print(f"\n{'='*60}")
    print("THỐNG KÊ DATASET")
    print(f"{'='*60}")
    print(f"Tổng số file: {len(df)}")
    print(f"\nPhân bố theo cảm xúc:")
    print(df['emotion'].value_counts())
    print(f"\nPhân bố theo nguồn:")
    print(df['source'].value_counts())
    print(f"\nPhân bố theo giới tính:")
    print(df['gender'].value_counts())
    print(f"\n✓ Đã lưu thông tin vào {output_file}")

    return df


def main():
    print("="*60)
    print("SPEECH EMOTION RECOGNITION - DATA PREPARATION")
    print("="*60)

    print("\n📝 HƯỚNG DẪN TẢI DATASET:")
    print("-" * 60)
    print("\n1. RAVDESS Dataset (Ryerson Audio-Visual Database)")
    print("   - Truy cập: https://zenodo.org/record/1188976")
    print("   - Tải file: Audio_Speech_Actors_01-24.zip")
    print("   - Giải nén vào thư mục: data/raw/RAVDESS/")

    print("\n2. TESS Dataset (Toronto Emotional Speech Set)")
    print("   - Truy cập: https://tspace.library.utoronto.ca/handle/1807/24487")
    print("   - Tải file: TESS Toronto emotional speech set data.zip")
    print("   - Giải nén vào thư mục: data/raw/TESS/")

    print("\n" + "="*60)
    print("SAU KHI TẢI VÀ GIẢI NÉN, CHẠY LẠI SCRIPT NÀY")
    print("="*60)

    # Kiểm tra xem đã có data chưa
    data_dir = Path('data/raw')
    wav_files = list(data_dir.rglob('*.wav'))

    if len(wav_files) == 0:
        print("\n⚠️  Chưa tìm thấy file audio nào!")
        print("Vui lòng tải và giải nén dataset theo hướng dẫn trên.")
        return

    print(f"\n✓ Đã tìm thấy {len(wav_files)} file audio")
    print("\nĐang phân tích dataset...")

    # Tạo file CSV thông tin dataset
    df = create_dataset_info()

    print("\n✅ HOÀN THÀNH BƯỚC 1!")
    print("Tiếp theo: Chạy 2_feature_extraction.py")


if __name__ == "__main__":
    main()
