import os
import torch
from torch.utils.data import Dataset
from src.utils import audio_to_spectrogram, midi_to_pianoroll, SAMPLE_RATE 
import librosa
import numpy as np

# 배치학습효율을 위한 오디오 데이터 길이 제한
MIN_TIME_STEPS = 100
MAX_TIME_STEPS = 4000

# Data Augmentation 하이퍼파라미터
NOISE_FACTOR = 0.01 # 노이즈 조절
GAIN_DB_MIN = -3.0 # 음량 조절
GAIN_DB_MAX = 3.0

# __len__, __getitem__ 를 정의하여 이터레이터로 만듬
class DrumDataset(Dataset):

    def __init__(self, data_dir, num_classes, is_train=True):

        self.data_dir = data_dir
        self.num_classes = num_classes
        
        # 해당 디렉토리에서 오디오파일 목록을 불러옴
        self.audio_files = sorted([f for f in os.listdir(data_dir) if f.endswith(('.wav', '.mp3'))])

        self.is_train = is_train # 훈련 데이터셋인지 여부


    # 오디오파일 갯수 (데이터셋의 크기) 리턴
    def __len__(self):
        return len(self.audio_files) 


    # 인덱스(idx)에 해당하는 샘플(스펙트로그램, 피아노롤)을 리턴
    def __getitem__(self, idx):
        audio_name = self.audio_files[idx] # 파일이름.확장자
        base_name = os.path.splitext(audio_name)[0] # 파일이름
        
        audio_path = os.path.join(self.data_dir, audio_name) # 디렉토리 + 파일이름.확장자  -> 오디오파일경로
        midi_path = os.path.join(self.data_dir, base_name + '.midi') # 디렉토리 + 파일이름.midi  -> 미디파일경로
        
        try:
            # 오디오데이터를 불러옵니다. (+ 학습데이터면 노이즈 추가)
            y, sr = librosa.load(audio_path, sr=SAMPLE_RATE)

            if self.is_train: # 학습데이터라면 data augmentation 적용
                # 랜덤 음량 조절
                gain_db = np.random.uniform(GAIN_DB_MIN, GAIN_DB_MAX)
                gain_linear = 10.0 ** (gain_db / 20.0) # 데시벨 단위를 선형스케일(배율)로 변환
                y = y * gain_linear
                
                # 랜덤 노이즈 추가
                noise = np.random.randn(len(y))
                noised_y = y + noise * NOISE_FACTOR
                noised_y = np.clip(noised_y, -1.0, 1.0) # 피크를 잡아줌
                y = noised_y

            # 불러온 오디오데이터(y)로 스펙트로그램을 생성합니다.
            spectrogram = audio_to_spectrogram(y, sr)
            
            # 너무 길거나 짧은 데이터는 건너뛰기
            if spectrogram.shape[2] < MIN_TIME_STEPS or spectrogram.shape[2] > MAX_TIME_STEPS:
                return None, None

            # 미디파일로 피아노롤(ground-truth) 생성.
            audio_duration = len(y) / sr
            piano_roll = midi_to_pianoroll(midi_path, self.num_classes, audio_duration)

            return spectrogram, piano_roll

        except Exception as e:
            # 에러 발생 시 None을 반환하여 DataLoader가 무시하도록 함
            print(f"Error processing {audio_path}: {e}")
            return None, None