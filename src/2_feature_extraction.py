"""
Speech Emotion Recognition - Feature Extraction
Bước 2: Tiền xử lý và trích xuất đặc trưng từ audio
"""

import os
import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


class AudioPreprocessor:
    """Tiền xử lý audio: noise reduction, normalization"""

    def __init__(self, sr=22050, duration=3):
        self.sr = sr  # Sample rate
        self.duration = duration  # Duration in seconds
        self.max_length = sr * duration

    def load_audio(self, filepath):
        """Load audio file"""
        try:
            # Load audio
            audio, sr = librosa.load(
                filepath, sr=self.sr, duration=self.duration)
            return audio
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
            return None

    def reduce_noise(self, audio):
        """Simple noise reduction using spectral gating"""
        # Compute short-time Fourier transform
        stft = librosa.stft(audio)
        magnitude = np.abs(stft)

        # Estimate noise floor (bottom 5% of magnitudes)
        noise_floor = np.percentile(magnitude, 5)

        # Create mask: suppress frequencies below 2x noise floor
        mask = magnitude > (2 * noise_floor)

        # Apply mask
        stft_denoised = stft * mask

        # Inverse STFT
        audio_denoised = librosa.istft(stft_denoised)

        return audio_denoised

    def normalize(self, audio):
        """Normalize audio to [-1, 1] range"""
        if np.max(np.abs(audio)) > 0:
            return audio / np.max(np.abs(audio))
        return audio

    def pad_or_truncate(self, audio):
        """Pad hoặc cắt audio về cùng độ dài"""
        if len(audio) < self.max_length:
            # Pad with zeros
            pad_length = self.max_length - len(audio)
            audio = np.pad(audio, (0, pad_length), mode='constant')
        else:
            # Truncate
            audio = audio[:self.max_length]
        return audio

    def preprocess(self, filepath):
        """Pipeline xử lý hoàn chỉnh"""
        # Load
        audio = self.load_audio(filepath)
        if audio is None:
            return None

        # Reduce noise
        audio = self.reduce_noise(audio)

        # Normalize
        audio = self.normalize(audio)

        # Pad or truncate
        audio = self.pad_or_truncate(audio)

        return audio


class FeatureExtractor:
    """Trích xuất đặc trưng: MFCC, Mel-Spectrogram, Chroma, Spectral Contrast"""

    def __init__(self, sr=22050):
        self.sr = sr

    def extract_mfcc(self, audio, n_mfcc=40):
        """Extract MFCC features"""
        mfcc = librosa.feature.mfcc(y=audio, sr=self.sr, n_mfcc=n_mfcc)
        return mfcc

    def extract_mel_spectrogram(self, audio, n_mels=128):
        """Extract Mel-Spectrogram"""
        mel_spec = librosa.feature.melspectrogram(
            y=audio, sr=self.sr, n_mels=n_mels)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_spec_db

    def extract_chroma(self, audio):
        """Extract Chroma features"""
        chroma = librosa.feature.chroma_stft(y=audio, sr=self.sr)
        return chroma

    def extract_spectral_contrast(self, audio):
        """Extract Spectral Contrast"""
        contrast = librosa.feature.spectral_contrast(y=audio, sr=self.sr)
        return contrast

    def extract_zcr(self, audio):
        """Extract Zero Crossing Rate"""
        zcr = librosa.feature.zero_crossing_rate(audio)
        return zcr

    def extract_rms(self, audio):
        """Extract Root Mean Square Energy"""
        rms = librosa.feature.rms(y=audio)
        return rms

    def extract_all_features(self, audio):
        """Trích xuất tất cả features"""
        features = {}

        # MFCC (40 coefficients)
        mfcc = self.extract_mfcc(audio, n_mfcc=40)
        features['mfcc_mean'] = np.mean(mfcc, axis=1)
        features['mfcc_std'] = np.std(mfcc, axis=1)

        # Mel-Spectrogram
        mel_spec = self.extract_mel_spectrogram(audio, n_mels=128)
        features['mel_spec_mean'] = np.mean(mel_spec, axis=1)
        features['mel_spec_std'] = np.std(mel_spec, axis=1)

        # Chroma
        chroma = self.extract_chroma(audio)
        features['chroma_mean'] = np.mean(chroma, axis=1)
        features['chroma_std'] = np.std(chroma, axis=1)

        # Spectral Contrast
        contrast = self.extract_spectral_contrast(audio)
        features['contrast_mean'] = np.mean(contrast, axis=1)
        features['contrast_std'] = np.std(contrast, axis=1)

        # ZCR
        zcr = self.extract_zcr(audio)
        features['zcr_mean'] = np.mean(zcr)
        features['zcr_std'] = np.std(zcr)

        # RMS
        rms = self.extract_rms(audio)
        features['rms_mean'] = np.mean(rms)
        features['rms_std'] = np.std(rms)

        return features

    def extract_mel_spectrogram_for_cnn(self, audio, n_mels=128):
        """Extract Mel-Spectrogram cho CNN (2D input)"""
        mel_spec = librosa.feature.melspectrogram(
            y=audio, sr=self.sr, n_mels=n_mels)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_spec_db


def visualize_audio_features(filepath, preprocessor, extractor):
    """Visualize waveform và features của một file audio"""
    # Preprocess
    audio = preprocessor.preprocess(filepath)
    if audio is None:
        return

    # Create figure
    fig, axes = plt.subplots(3, 2, figsize=(15, 12))
    fig.suptitle(f'Audio Features: {Path(filepath).name}', fontsize=16)

    # Waveform
    axes[0, 0].plot(audio)
    axes[0, 0].set_title('Waveform')
    axes[0, 0].set_xlabel('Sample')
    axes[0, 0].set_ylabel('Amplitude')

    # MFCC
    mfcc = extractor.extract_mfcc(audio)
    librosa.display.specshow(
        mfcc, x_axis='time', ax=axes[0, 1], cmap='viridis')
    axes[0, 1].set_title('MFCC')

    # Mel-Spectrogram
    mel_spec = extractor.extract_mel_spectrogram(audio)
    librosa.display.specshow(mel_spec, x_axis='time', y_axis='mel',
                             ax=axes[1, 0], cmap='viridis')
    axes[1, 0].set_title('Mel-Spectrogram')

    # Chroma
    chroma = extractor.extract_chroma(audio)
    librosa.display.specshow(chroma, x_axis='time', y_axis='chroma',
                             ax=axes[1, 1], cmap='viridis')
    axes[1, 1].set_title('Chroma')

    # Spectral Contrast
    contrast = extractor.extract_spectral_contrast(audio)
    librosa.display.specshow(contrast, x_axis='time',
                             ax=axes[2, 0], cmap='viridis')
    axes[2, 0].set_title('Spectral Contrast')

    # ZCR
    zcr = extractor.extract_zcr(audio)
    axes[2, 1].plot(zcr.T)
    axes[2, 1].set_title('Zero Crossing Rate')
    axes[2, 1].set_xlabel('Frame')

    plt.tight_layout()

    # Save
    output_dir = Path('results/visualizations')
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / f'features_{Path(filepath).stem}.png', dpi=150)
    plt.close()


def process_dataset():
    """Xử lý toàn bộ dataset"""
    # Load dataset info
    df = pd.read_csv('data/dataset_info.csv')

    print(f"Đang xử lý {len(df)} file audio...")

    # Initialize
    preprocessor = AudioPreprocessor(sr=22050, duration=3)
    extractor = FeatureExtractor(sr=22050)

    # Process each file
    processed_data = []
    mel_spectrograms = []
    labels = []

    for idx, row in tqdm(df.iterrows(), total=len(df)):
        filepath = row['filename']

        # Preprocess
        audio = preprocessor.preprocess(filepath)
        if audio is None:
            continue

        # Extract mel-spectrogram for CNN
        mel_spec = extractor.extract_mel_spectrogram_for_cnn(audio)
        mel_spectrograms.append(mel_spec)
        labels.append(row['emotion'])

        # Visualize first few samples
        if idx < 3:
            visualize_audio_features(filepath, preprocessor, extractor)

    # Save processed data
    output_dir = Path('data/processed')
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save mel-spectrograms
    np.save(output_dir / 'mel_spectrograms.npy', np.array(mel_spectrograms))
    np.save(output_dir / 'labels.npy', np.array(labels))

    print(f"\n✓ Đã xử lý {len(mel_spectrograms)} file")
    print(f"✓ Shape của mel-spectrograms: {np.array(mel_spectrograms).shape}")
    print(f"✓ Số lượng labels: {len(labels)}")

    # Statistics
    print(f"\nPhân bố cảm xúc:")
    unique, counts = np.unique(labels, return_counts=True)
    for emotion, count in zip(unique, counts):
        print(f"  {emotion}: {count}")

    return mel_spectrograms, labels


def main():
    print("="*60)
    print("SPEECH EMOTION RECOGNITION - FEATURE EXTRACTION")
    print("="*60)

    # Check if dataset_info exists
    if not Path('data/dataset_info.csv').exists():
        print("⚠️  Chưa có file dataset_info.csv")
        print("Vui lòng chạy 1_data_preparation.py trước!")
        return

    # Process dataset
    mel_spectrograms, labels = process_dataset()

    print("\n✅ HOÀN THÀNH BƯỚC 2!")
    print("Tiếp theo: Chạy 3_train_model.py")


if __name__ == "__main__":
    main()
