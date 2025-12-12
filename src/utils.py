import librosa
import numpy as np
import mido
import torch

SAMPLE_RATE = 44100
N_FFT = 2048 # FFT를 수행할 샘플의 길이 -> 주파수 해상도 결정
HOP_LENGTH = 64
N_MELS = 256 # freq-bin 수
DOWNSAMPLE_FACTOR = 4 # pooling에 의한 시간 차원 downsample 비율


# 오디오 데이터 배열(y)을 Mel-Spectrogram으로 변환
# Mel-Spectrogram: Mel-scale spectrogram
# Mel-scale: 실제 주파수를 사람이 인지하는 주파수로 변형하는 척도
def audio_to_spectrogram(y, sr):
    try:
        mel_spectrogram = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS)
        log_mel_spectrogram = librosa.power_to_db(mel_spectrogram, ref=np.max) # 진폭제곱값을 dB단위로 변환 (편차를 줄임)
        
        # CNN 입력 형태로 변환
        spectrogram_tensor = torch.from_numpy(log_mel_spectrogram).float().unsqueeze(0) # float형 텐서로 변환, 채널차원 추가
        # shape: (1, freq_bins, time_steps)

        return spectrogram_tensor
    
    except Exception as e:
        print(f"Error: {e}")
        return None



# 미디파일을 피아노롤 텐서로 변환
def midi_to_pianoroll(midi_path, num_classes, duration_in_sec):
    
    mid = mido.MidiFile(midi_path)
    
    # 빈 피아노롤 생성
    num_time_steps = int(duration_in_sec * SAMPLE_RATE / HOP_LENGTH / DOWNSAMPLE_FACTOR)
    piano_roll = np.zeros((num_time_steps, num_classes))
    
    # 드럼 맵 정의
    # 크래쉬(0), 하이햇(1), 킥(2), 스네어(3), 스몰탐(4), 라지탐(5), 플로어탐(6), 라이드(7)
    drum_map = {49: 0 ,  52: 0 ,  55: 0 ,  57: 0 , 
                42: 1 ,  44: 1 ,  46: 1 ,  
                35: 2 ,  36: 2 , 
                37: 3 ,  38: 3 ,  39: 3 ,  40: 3 , 
                48: 4 ,  50: 4 , 
                45: 5 ,  47: 5 , 
                41: 6 ,  43: 6 , 
                51: 7 ,  53: 7 ,  59: 7 ,
                }

    absolute_time_sec = 0.0
    for msg in mid:
        absolute_time_sec += msg.time # 델타 타임(초)을 누적

        # print(f"msg.type: {msg.type}")
        # print(f"msg.time: {msg.time}")
        # print(f"absolute_time_sec: {absolute_time_sec}")

        if msg.type == 'note_on' and msg.velocity > 0:
            if msg.note in drum_map:
                class_idx = drum_map[msg.note]
                
                # 누적된 절대 시간(초)을 피아노롤의 타임스텝으로 변환
                time_step = int(absolute_time_sec * SAMPLE_RATE / HOP_LENGTH / DOWNSAMPLE_FACTOR)
                
                # 피아노롤에 노트 활성화
                if time_step < num_time_steps:
                    piano_roll[time_step, class_idx] = 1
                    
    return torch.from_numpy(piano_roll).float()




def output_to_midi(predictions, output_path, bpm=120, threshold=0.5):
    # predictions shape: (time_steps, num_classes)
    
    # 빈 미디파일, 빈 트랙 생성 후 미디파일에 트랙 삽입
    mid = mido.MidiFile()
    meta_track = mido.MidiTrack()
    mid.tracks.append(meta_track)
    meta_track.append(mido.MetaMessage('set_tempo', tempo=mido.bpm2tempo(bpm), time=0))
    track = mido.MidiTrack()
    mid.tracks.append(track)
    
    # 드럼 노트 번호 매핑
    # 크래쉬(0), 하이햇(1), 킥(2), 스네어(3), 스몰탐(4), 라지탐(5), 플로어탐(6), 라이드(7)
    drum_map = {0:49, 1:42, 2:35, 3:38, 4:48, 5:45, 6:41, 7:51 }

    ticks_per_sec = mid.ticks_per_beat * bpm / 60 # ticks_per_sec = ticks_per_beat / secs_per_beat = ticks_per_beat * beats_per_sec = ticks_per_beat * (bpm / 60)
    last_event_time_ticks = 0 # 미디파일은 마지막 이벤트로부터 경과된 시간(틱)으로 시간 기록
    active_notes = [False] * predictions.shape[1] # 활성화된 노트를 추적하기 위한 배열

    for time_step, frame in enumerate(predictions):
        current_time_ticks = int((time_step * DOWNSAMPLE_FACTOR * HOP_LENGTH / SAMPLE_RATE) * ticks_per_sec) # 현재 time_step을 틱 단위로 변환
        
        for drum_idx, prob in enumerate(frame): # 각 드럼클래스별 확률 루프
            note = drum_map.get(drum_idx)
            if note is None: continue

            if prob > threshold and not active_notes[drum_idx]: # 노트가 시작됐다고 예측했을때
                delta_ticks = current_time_ticks - last_event_time_ticks # 마지막 이벤트 이후 경과된 틱 계산
                track.append(mido.Message('note_on', note=note, velocity=100, time=delta_ticks)) # note_on 메세지 추가
                active_notes[drum_idx] = True # 노트 활성화 상태로 변경
                last_event_time_ticks = current_time_ticks # 마지막 이벤트 시간 업데이트

            elif prob <= threshold and active_notes[drum_idx]: # 노트가 끝났다고 예측했을때
                delta_ticks = current_time_ticks - last_event_time_ticks # ''
                track.append(mido.Message('note_off', note=note, velocity=0, time=delta_ticks)) # note_off 메세지 추가
                active_notes[drum_idx] = False # ''
                last_event_time_ticks = current_time_ticks # ''
    
    mid.save(output_path) # 만들어진 미디를 미디파일로 저장
    
    print(f"MIDI file saved to {output_path}")