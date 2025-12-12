import cv2
import os
import mediapipe as mp
import numpy as np
import json

# Configurações
VIDEOS_DIR = r".\BancoLocal\Palavras Libras"
OUTPUT_DIR = r".\backend\data\SEQUENCIAS_LIBRAS"

# Criar diretórios
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Inicializar MediaPipe
mp_holistic = mp.solutions.holistic

print("=== EXTRATOR DE GESTOS CONTÍNUOS PARA LIBRAS ===")
print(f"Vídeos: {VIDEOS_DIR}")
print(f"Saída: {OUTPUT_DIR}")

def extrair_sequencia_completa(video_path, palavra):
    """Extrai sequência temporal COMPLETA de um gesto"""
    
    print(f"\n📹 Processando: '{palavra}'")
    
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"❌ Não conseguiu abrir vídeo")
        return None
    
    frames_totais = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    print(f"   ✅ {frames_totais} frames @ {fps} FPS")
    
    # Inicializar MediaPipe Holistic UMA VEZ
    holistic = mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    sequencia_completa = []
    frame_count = 0
    
    # Processar frames
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Converter para RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False
        
        # Processar frame
        results = holistic.process(frame_rgb)
        
        # Extrair features do frame - SIMPLIFICADO
        frame_features = []
        
        # SIM, este código pega posições do CORPO TODO:
        # 1. MÃOS (21 pontos cada)
        # 2. ROSTO (8 pontos-chave)
        # 3. CORPO/POSTURA (33 pontos)
        
        # 1. MÃO ESQUERDA (21 pontos * 3 coordenadas = 63 valores)
        if results.left_hand_landmarks:
            for landmark in results.left_hand_landmarks.landmark:
                # x, y, z são posições normalizadas (0 a 1)
                frame_features.extend([landmark.x, landmark.y, landmark.z])
        else:
            frame_features.extend([0.0] * 63)
        
        # 2. MÃO DIREITA (21 pontos * 3 = 63 valores)
        if results.right_hand_landmarks:
            for landmark in results.right_hand_landmarks.landmark:
                frame_features.extend([landmark.x, landmark.y, landmark.z])
        else:
            frame_features.extend([0.0] * 63)
        
        # 3. ROSTO - 8 pontos importantes para expressões faciais
        pontos_face = [33, 133, 362, 263, 61, 291, 0, 17]  # Nariz, olhos, boca
        if results.face_landmarks:
            for idx in pontos_face:
                if idx < len(results.face_landmarks.landmark):
                    lm = results.face_landmarks.landmark[idx]
                    frame_features.extend([lm.x, lm.y, lm.z])
                else:
                    frame_features.extend([0.0, 0.0, 0.0])
        else:
            frame_features.extend([0.0] * 24)  # 8 pontos * 3
        
        # 4. CORPO/POSTURA (33 pontos * 4 = 132 valores)
        # CADA PONTO tem: x, y, z, visibility (visibilidade)
        if results.pose_landmarks:
            for landmark in results.pose_landmarks.landmark:
                frame_features.extend([
                    landmark.x,           # Posição X normalizada
                    landmark.y,           # Posição Y normalizada  
                    landmark.z,           # Profundidade Z
                    landmark.visibility   # Quão visível está (0-1)
                ])
        else:
            frame_features.extend([0.0] * 132)
        
        # Total por frame: 63 + 63 + 24 + 132 = 282 features
        sequencia_completa.append(frame_features)
        frame_count += 1
        
        # Mostrar progresso simples
        if frame_count % 30 == 0:
            print(f"   📊 {frame_count}/{frames_totais} frames")
    
    cap.release()
    holistic.close()  # FECHAR o MediaPipe
    
    if frame_count == 0:
        print(f"❌ Nenhum frame extraído!")
        return None
    
    # Converter para numpy
    sequencia_array = np.array(sequencia_completa, dtype=np.float32)
    
    # Salvar sequência
    palavra_safe = palavra.replace(" ", "_")
    palavra_dir = os.path.join(OUTPUT_DIR, palavra_safe)
    os.makedirs(palavra_dir, exist_ok=True)
    
    output_path = os.path.join(palavra_dir, "sequencia_completa.npy")
    np.save(output_path, sequencia_array)
    
    # Salvar informações
    info_path = os.path.join(palavra_dir, "info.json")
    with open(info_path, 'w') as f:
        json.dump({
            'palavra': palavra,
            'frames': frame_count,
            'shape': sequencia_array.shape,
            'features_por_frame': 282,
            'descricao': '63(mao_esq) + 63(mao_dir) + 24(rosto) + 132(corpo) = 282'
        }, f, indent=2)
    
    print(f"  ✅ Salvo: {output_path}")
    print(f"     Shape: {sequencia_array.shape}")
    print(f"     Features por frame: 282")
    
    return sequencia_array.shape

# Verificar se a pasta existe
if not os.path.exists(VIDEOS_DIR):
    print(f"❌ Pasta não encontrada: {VIDEOS_DIR}")
    exit()

# Listar vídeos
video_files = [f for f in os.listdir(VIDEOS_DIR) 
               if f.lower().endswith(('.mp4', '.mov', '.avi'))]

if not video_files:
    print(f"❌ Nenhum vídeo encontrado")
    exit()

print(f"\n📁 Encontrados {len(video_files)} vídeos")

# Processar vídeos
videos_processados = 0
erros = []

for arquivo in video_files:
    palavra = os.path.splitext(arquivo)[0].strip()
    video_path = os.path.join(VIDEOS_DIR, arquivo)
    
    try:
        print(f"\n{'='*60}")
        shape = extrair_sequencia_completa(video_path, palavra)
        if shape:
            videos_processados += 1
        else:
            erros.append(arquivo)
    except Exception as e:
        print(f"❌ ERRO em '{arquivo}': {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        erros.append(arquivo)

print(f"\n{'='*60}")
print(f"📊 RESUMO:")
print(f"✅ Vídeos processados: {videos_processados}/{len(video_files)}")
print(f"❌ Com erro: {len(erros)}")

if videos_processados > 0:
    print(f"\n🎉 Dados salvos em: {OUTPUT_DIR}")
    print("Próximo: python treinar_lstm_libras.py")
else:
    print(f"\n⚠️  Nenhum vídeo processado!")

print(f"{'='*60}")