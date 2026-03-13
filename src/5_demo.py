"""
Speech Emotion Recognition - Demo
Bước 5: Demo nhận dạng cảm xúc từ file audio mới
"""
import warnings
from pathlib import Path
import time
import librosa
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import sounddevice as sd
import soundfile as sf
from tensorflow import keras

warnings.filterwarnings('ignore')


class EmotionPredictor:
    """Predictor cho Speech Emotion Recognition"""

    def __init__(self, model_path='models/best_model.h5',
                 classes_path='models/label_encoder_classes.npy'):
        # Load model
        self.model = keras.models.load_model(model_path)

        # Load classes
        self.classes = np.load(classes_path, allow_pickle=True)

        # Audio parameters (same as training)
        self.sr = 22050
        self.duration = 3
        self.max_length = self.sr * self.duration

        print(f"✓ Loaded model: {model_path}")
        print(f"✓ Classes: {', '.join(self.classes)}")

    def preprocess_audio(self, input_audio):
        """Tiền xử lý audio (giống training)"""
        # Load
        if isinstance(input_audio, str):
            audio, _ = librosa.load(
                input_audio, sr=self.sr, duration=self.duration)
        else:
            audio = input_audio

        # Noise reduction
        stft = librosa.stft(audio)
        magnitude = np.abs(stft)
        noise_floor = np.percentile(magnitude, 5)
        mask = magnitude > (2 * noise_floor)
        stft_denoised = stft * mask
        audio = librosa.istft(stft_denoised)

        # Normalize
        if np.max(np.abs(audio)) > 0:
            audio = audio / np.max(np.abs(audio))

        # Pad or truncate
        if len(audio) < self.max_length:
            audio = np.pad(audio, (0, self.max_length -
                           len(audio)), mode='constant')
        else:
            audio = audio[:self.max_length]

        return audio

    def extract_features(self, audio):
        """Trích xuất mel-spectrogram"""
        mel_spec = librosa.feature.melspectrogram(
            y=audio, sr=self.sr, n_mels=128)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_spec_db

    def predict(self, filepath):
        """Dự đoán cảm xúc từ file audio"""
        # Preprocess
        audio = self.preprocess_audio(filepath)

        # Extract features
        features = self.extract_features(audio)

        # Reshape for model
        features = np.expand_dims(features, axis=0)  # Add batch dimension

        # Predict
        predictions = self.model.predict(features, verbose=0)[0]

        # Get results
        results = {
            'emotion': self.classes[np.argmax(predictions)],
            'confidence': float(np.max(predictions)),
            'probabilities': {
                emotion: float(prob)
                for emotion, prob in zip(self.classes, predictions)
            }
        }

        return results, audio, features[0]

    def predict_and_visualize(self, filepath, save_path=None):
        """Dự đoán và visualize kết quả"""
        # Predict
        results, audio, mel_spec = self.predict(filepath)

        # Create visualization
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)

        # Title
        fig.suptitle(f'Emotion Recognition Result: {results["emotion"].upper()} '
                     f'({results["confidence"]*100:.1f}%)',
                     fontsize=18, fontweight='bold')

        # 1. Waveform
        ax1 = fig.add_subplot(gs[0, :])
        librosa.display.waveshow(audio, sr=self.sr, ax=ax1)
        ax1.set_title('Audio Waveform', fontsize=14, pad=10)
        ax1.set_xlabel('Time (s)')
        ax1.set_ylabel('Amplitude')
        ax1.grid(True, alpha=0.3)

        # 2. Mel-Spectrogram
        ax2 = fig.add_subplot(gs[1, :])
        img = librosa.display.specshow(mel_spec, x_axis='time', y_axis='mel',
                                       sr=self.sr, ax=ax2, cmap='viridis')
        ax2.set_title('Mel-Spectrogram', fontsize=14, pad=10)
        fig.colorbar(img, ax=ax2, format='%+2.0f dB')

        # 3. Probability Distribution (Bar Chart)
        ax3 = fig.add_subplot(gs[2, 0])
        probs = results['probabilities']
        emotions = list(probs.keys())
        values = list(probs.values())

        colors = ['#2ecc71' if e == results['emotion'] else '#95a5a6'
                  for e in emotions]
        bars = ax3.barh(emotions, values, color=colors, alpha=0.8)
        ax3.set_xlabel('Probability', fontsize=12)
        ax3.set_title('Emotion Probabilities', fontsize=14, pad=10)
        ax3.set_xlim([0, 1])
        ax3.grid(axis='x', alpha=0.3)

        # Add value labels
        for bar in bars:
            width = bar.get_width()
            ax3.text(width + 0.02, bar.get_y() + bar.get_height()/2,
                     f'{width:.1%}', ha='left', va='center', fontsize=10)

        # 4. Probability Distribution (Pie Chart)
        ax4 = fig.add_subplot(gs[2, 1])

        # Only show top 5 emotions
        sorted_probs = sorted(
            probs.items(), key=lambda x: x[1], reverse=True)[:5]
        top_emotions = [e for e, _ in sorted_probs]
        top_values = [v for _, v in sorted_probs]

        colors_pie = ['#2ecc71' if e == results['emotion'] else None
                      for e in top_emotions]
        explode = [0.1 if e == results['emotion'] else 0 for e in top_emotions]

        ax4.pie(top_values, labels=top_emotions, autopct='%1.1f%%',
                startangle=90, explode=explode, colors=colors_pie)
        ax4.set_title('Top 5 Predictions', fontsize=14, pad=10)

        # Save or show
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Đã lưu visualization: {save_path}")
        else:
            plt.show()

        plt.close()

        return results


def record_audio(duration=3, sr=22050, save_path="temp_record.wav"):
    """Record audio từ microphone"""
    print("🎤 Recording...")

    audio = sd.rec(int(duration * sr),
                   samplerate=sr,
                   channels=1)

    sd.wait()
    audio = audio.flatten()
    sf.write(save_path, audio, sr)
    print("✓ Recording finished")
    return save_path


def record_audio_realtime(duration=3, sr=22050):
    """Record audio từ microphone (không lưu file)"""

    audio = sd.rec(int(duration * sr),
                   samplerate=sr,
                   channels=1)

    sd.wait()

    return audio.flatten()


def interactive_demo():
    """Demo tương tác"""
    print("="*60)
    print("SPEECH EMOTION RECOGNITION - INTERACTIVE DEMO")
    print("="*60)

    # Initialize predictor
    predictor = EmotionPredictor()

    # Create demo directory
    demo_dir = Path('demo_results')
    demo_dir.mkdir(exist_ok=True)

    while True:
        print("\n" + "-"*60)
        print("Nhập đường dẫn file audio (hoặc 'q' để thoát):")
        filepath = input("> ").strip()

        if filepath.lower() == 'q':
            print("\nThoát demo. Tạm biệt!")
            break

        # Check file exists
        if not Path(filepath).exists():
            print(f"⚠️  File không tồn tại: {filepath}")
            continue

        try:
            # Predict
            print(f"\nĐang phân tích: {filepath}")
            print("-"*60)

            # Save path
            filename = Path(filepath).stem
            save_path = demo_dir / f'result_{filename}.png'

            # Predict and visualize
            results = predictor.predict_and_visualize(filepath, save_path)

            # Print results
            print(f"\n{'='*60}")
            print(f"🎯 DỰ ĐOÁN: {results['emotion'].upper()}")
            print(f"📊 ĐỘ TIN CẬY: {results['confidence']*100:.2f}%")
            print(f"{'='*60}")

            print("\nCác cảm xúc khác:")
            sorted_probs = sorted(results['probabilities'].items(),
                                  key=lambda x: x[1], reverse=True)
            for emotion, prob in sorted_probs[1:]:
                bar_length = int(prob * 30)
                bar = '█' * bar_length + '░' * (30 - bar_length)
                print(f"  {emotion:12s} {bar} {prob*100:5.2f}%")

        except Exception as e:
            print(f"❌ Lỗi khi xử lý file: {e}")


def batch_demo():
    """Demo xử lý nhiều file cùng lúc"""
    print("="*60)
    print("SPEECH EMOTION RECOGNITION - BATCH DEMO")
    print("="*60)

    # Initialize predictor
    predictor = EmotionPredictor()

    # Get directory
    print("\nNhập đường dẫn thư mục chứa file audio:")
    dir_path = input("> ").strip()

    if not Path(dir_path).exists():
        print(f"⚠️  Thư mục không tồn tại: {dir_path}")
        return

    # Find audio files
    audio_files = list(Path(dir_path).glob('*.wav'))
    audio_files.extend(list(Path(dir_path).glob('*.mp3')))

    if len(audio_files) == 0:
        print("⚠️  Không tìm thấy file audio nào (.wav hoặc .mp3)")
        return

    print(f"\nTìm thấy {len(audio_files)} file audio")
    print("Đang xử lý...\n")

    # Create results directory
    results_dir = Path('batch_demo_results')
    results_dir.mkdir(exist_ok=True)

    # Process each file
    all_results = []
    for idx, filepath in enumerate(audio_files, 1):
        try:
            print(f"[{idx}/{len(audio_files)}] {filepath.name}...", end=' ')

            # Predict
            results, _, _ = predictor.predict(str(filepath))

            # Save visualization
            save_path = results_dir / f'{filepath.stem}_result.png'
            predictor.predict_and_visualize(str(filepath), save_path)

            # Store results
            all_results.append({
                'filename': filepath.name,
                'emotion': results['emotion'],
                'confidence': results['confidence']
            })

            print(f"✓ {results['emotion']} ({results['confidence']*100:.1f}%)")

        except Exception as e:
            print(f"❌ Lỗi: {e}")

    # Summary
    print(f"\n{'='*60}")
    print("KẾT QUẢ TỔNG HỢP")
    print(f"{'='*60}")

    import pandas as pd
    df = pd.DataFrame(all_results)

    print("\nPhân bố cảm xúc:")
    print(df['emotion'].value_counts())

    print(f"\nĐộ tin cậy trung bình: {df['confidence'].mean()*100:.2f}%")

    # Save results
    csv_path = results_dir / 'batch_results.csv'
    df.to_csv(csv_path, index=False)
    print(f"\n✓ Đã lưu kết quả: {csv_path}")


def microphone_demo():
    """Demo nhận dạng cảm xúc từ microphone"""
    print("MICROPHONE EMOTION RECOGNITION")

    predictor = EmotionPredictor()

    while True:

        user_input = input("\nNhấn ENTER để ghi âm (q để thoát): ")

        if user_input.lower() == 'q':
            print("Thoát microphone demo")
            break

        # record audio
        audio_path = record_audio()

        # predict emotion
        results = predictor.predict_and_visualize(audio_path)

        print("\nEmotion:", results['emotion'])
        print("Confidence:", f"{results['confidence']*100:.2f}%")


def realtime_demo():
    """Nhận diện cảm xúc realtime từ microphone"""

    print("="*60)
    print("REALTIME EMOTION RECOGNITION")
    print("="*60)

    predictor = EmotionPredictor()

    print("\n🎤 Bắt đầu nghe microphone...")
    print("Nhấn Ctrl + C để dừng\n")

    try:

        while True:

            # record 3 giây
            audio = record_audio_realtime()

            # preprocess giống model
            audio = predictor.preprocess_audio(audio)

            # extract feature
            features = predictor.extract_features(audio)

            features = np.expand_dims(features, axis=0)

            # predict
            preds = predictor.model.predict(features, verbose=0)[0]

            emotion = predictor.classes[np.argmax(preds)]
            confidence = np.max(preds)

            print(
                f" {emotion.upper()}  |  Confidence: {confidence*100:.1f}%")

            time.sleep(0.5)

    except KeyboardInterrupt:

        print("\n\nRealtime demo stopped.")


def main():
    print("\n🎤 SPEECH EMOTION RECOGNITION DEMO 🎤\n")
    print("Chọn chế độ:")
    print("1. Interactive Demo (file)")
    print("2. Batch Demo (folder)")
    print("3. Microphone Demo")
    print("4. Realtime Emotion Detection")
    print("5. Thoát")

    choice = input("\nNhập lựa chọn (1/2/3/4/5): ").strip()

    if choice == '1':
        interactive_demo()
    elif choice == '2':
        batch_demo()
    elif choice == '3':
        microphone_demo()
    elif choice == '4':
        realtime_demo()
    elif choice == '5':
        print("Tạm biệt!")
    else:
        print("Lựa chọn không hợp lệ!")


if __name__ == "__main__":
    main()
