import torch
import librosa
import pyloudnorm as pyln
import os

from src.utils import audio_to_spectrogram, output_to_midi
from src.utils import SAMPLE_RATE, N_MELS, HOP_LENGTH, DOWNSAMPLE_FACTOR

NUM_CLASSES = 8
BPM = 120
TARGET_LUFS = -23.0

MODEL_NAME = 'models_haug'
from src.model import DrumCRNN

MODEL_EPOCH = [5]  # 사용할 모델 에포크 (리스트)
MODEL_PATH = f'{MODEL_NAME}/drum_crnn_epoch_{MODEL_EPOCH}.pth'  # 학습된 모델 파일 경로

filename = '좋은밤좋은꿈_(Drums)_htdemucs_ft'
AUDIO_PATH = f'drum_audio/{filename}.wav'
OUTPUT_PATH = f'output/{MODEL_NAME}_{MODEL_EPOCH}epoch_{filename}_pred.mid'

def transcribe(y, sr, model_path, output_path):
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 오디오 -> 스펙트로그램
    spectrogram = audio_to_spectrogram(y, sr)
    if spectrogram is None:
        return
    
    # 배치 차원 추가 및 디바이스로 이동
    spectrogram = spectrogram.unsqueeze(0).to(device)

    # 모델 로드
    model = DrumCRNN(freq_bins=N_MELS, num_classes=NUM_CLASSES).to(device)
    checkpoint = torch.load(model_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval() # 모델을 eval 모드로 설정

    print("Model loaded successfully.")

    
    # 예측 수행
    with torch.no_grad():
        predictions = model(spectrogram)
    
    # 배치 차원 제거
    predictions = predictions.squeeze(0).cpu().numpy()

    # 모델의 예측(확률)을 MIDI 파일로 변환
    output_to_midi(predictions, output_path, bpm=BPM, threshold=0.5)

def main():

    for filename in os.listdir("drum_audio"):

        # 오디오 로드
        y, sr = librosa.load(f'drum_audio/{filename}', sr=44100)
        
        # 라우드니스 정규화 수행
        meter = pyln.Meter(sr)
        loudness = meter.integrated_loudness(y)
        normalized_y = pyln.normalize.loudness(y, loudness, TARGET_LUFS)

        
        model_epochs = MODEL_EPOCH
        try:
            iter(model_epochs)
            for epoch in model_epochs:
                model_path = f'{MODEL_NAME}/drum_crnn_epoch_{epoch}.pth'
                output_path = f'output/{MODEL_NAME}_{epoch}epoch_{filename}_pred.mid'
                transcribe(y=normalized_y, 
                sr=sr,
                model_path=model_path, 
                output_path=output_path)
                
        except TypeError:
            model_path = f'{MODEL_NAME}/drum_crnn_epoch_{MODEL_EPOCH}.pth'
            output_path = f'output/{MODEL_NAME}_{MODEL_EPOCH}epoch_{filename}_pred.mid'
            transcribe(y=normalized_y, 
                sr=sr,
                model_path=model_path, 
                output_path=OUTPUT_PATH)


if __name__ == '__main__':
    main()