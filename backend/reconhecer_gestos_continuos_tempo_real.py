import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import time
from collections import deque
import pyttsx3
import threading
import os

print("=== SISTEMA DE RECONHECIMENTO DE GESTOS CONTÍNUOS EM LIBRAS ===")

# 1. Carregar modelo treinado
MODEL_PATH = r".\backend\Model\lstmModel.h5"
LABELS_PATH = r".\backend\Model\labels_gestos.txt"

if not os.path.exists(MODEL_PATH):
    print(f"❌ Modelo não encontrado: {MODEL_PATH}")
    print("Execute primeiro: python treinar_lstm.py")
    exit()

print(f"📦 Carregando modelo LSTM: {MODEL_PATH}")
model = tf.keras.models.load_model(MODEL_PATH)

# Carregar labels
labels = {}
with open(LABELS_PATH, 'r', encoding='utf-8') as f:
    for line in f:
        idx, palavra = line.strip().split(':', 1)
        labels[int(idx)] = palavra

print(f"✅ Modelo carregado com {len(labels)} gestos:")
for idx, palavra in labels.items():
    print(f"   {idx}: {palavra}")

# 2. Configurações do sistema em tempo real
SEQUENCE_LENGTH = 60  # DEVE SER IGUAL AO TREINAMENTO
FEATURES_PER_FRAME = 288  # DEVE SER IGUAL AO TREINAMENTO
SEQUENCE_BUFFER = deque(maxlen=SEQUENCE_LENGTH)

# Limiares
CONFIANCA_MINIMA = 0.6  # 60% de confiança mínima
INTERVALO_PREDICAO = 3  # segundos entre predições
COOLDOWN_AFTER_DETECTION = 2  # segundos de "resfriamento" após detecção

# 3. Inicializar MediaPipe Holistic (captura completa)
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

holistic = mp_holistic.Holistic(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# 4. Inicializar síntese de voz
try:
    engine = pyttsx3.init()
    engine.setProperty('rate', 150)
    engine.setProperty('volume', 0.9)
    VOICE_AVAILABLE = True
except:
    print("⚠️  pyttsx3 não disponível (voz desativada)")
    VOICE_AVAILABLE = False

def falar_gesto(gesto):
    """Fala o gesto reconhecido"""
    if VOICE_AVAILABLE:
        def falar():
            engine.say(f"Gesto: {gesto}")
            engine.runAndWait()
        threading.Thread(target=falar).start()

def extrair_features_frame(frame):
    """Extrai 288 features de um frame (igual ao treinamento)"""
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_rgb.flags.writeable = False
    
    results = holistic.process(frame_rgb)
    
    features = []
    
    # Mão esquerda (63 features)
    if results.left_hand_landmarks:
        for landmark in results.left_hand_landmarks.landmark:
            features.extend([landmark.x, landmark.y, landmark.z])
    else:
        features.extend([0.0] * 63)
    
    # Mão direita (63 features)
    if results.right_hand_landmarks:
        for landmark in results.right_hand_landmarks.landmark:
            features.extend([landmark.x, landmark.y, landmark.z])
    else:
        features.extend([0.0] * 63)
    
    # Rosto (10 pontos-chave * 3 = 30 features)
    pontos_face = [33, 133, 362, 263, 61, 291, 0, 17, 78, 308]
    if results.face_landmarks:
        for idx in pontos_face:
            if idx < len(results.face_landmarks.landmark):
                lm = results.face_landmarks.landmark[idx]
                features.extend([lm.x, lm.y, lm.z])
            else:
                features.extend([0.0, 0.0, 0.0])
    else:
        features.extend([0.0] * 30)
    
    # Postura (132 features)
    if results.pose_landmarks:
        for landmark in results.pose_landmarks.landmark:
            features.extend([landmark.x, landmark.y, landmark.z, landmark.visibility])
    else:
        features.extend([0.0] * 132)
    
    return np.array(features, dtype=np.float32)

# 5. Sistema principal de captura
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Não foi possível abrir a câmera!")
    exit()

print("\n🎥 Sistema iniciado! Mostre um gesto completo em LIBRAS")
print("📋 Comandos:")
print("   'q' = Sair")
print("   'r' = Resetar buffer")
print("   'c' = Limpar última detecção")
print("   Espaço = Forçar predição")

# Variáveis de estado
ultimo_gesto = None
ultimo_tempo_deteccao = 0
ultimo_tempo_predicao = 0
buffer_status = "Coletando"
gesto_atual = None
confianca_atual = 0.0

# Loop principal
while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Espelhar para modo espelho (mais natural)
    frame = cv2.flip(frame, 1)
    altura, largura = frame.shape[:2]
    
    # Extrair features do frame atual
    features = extrair_features_frame(frame)
    
    # Adicionar ao buffer
    SEQUENCE_BUFFER.append(features)
    
    # Desenhar informações na tela
    # 1. Status do buffer
    buffer_preenchido = len(SEQUENCE_BUFFER)
    buffer_percentual = (buffer_preenchido / SEQUENCE_LENGTH) * 100
    
    cv2.putText(frame, f"BUFFER: {buffer_preenchido}/{SEQUENCE_LENGTH} frames", 
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Barra de progresso do buffer
    bar_width = 300
    bar_height = 20
    bar_filled = int((buffer_preenchido / SEQUENCE_LENGTH) * bar_width)
    cv2.rectangle(frame, (20, 60), (20 + bar_width, 60 + bar_height), (50, 50, 50), -1)
    cv2.rectangle(frame, (20, 60), (20 + bar_filled, 60 + bar_height), (0, 255, 0), -1)
    
    # 2. Quando buffer estiver cheio, fazer predição
    tempo_atual = time.time()
    
    if buffer_preenchido == SEQUENCE_LENGTH:
        buffer_status = "PRONTO"
        
        # Verificar intervalo de predição
        if tempo_atual - ultimo_tempo_predicao >= INTERVALO_PREDICAO:
            # Preparar sequência para predição
            sequencia = np.array(SEQUENCE_BUFFER).reshape(1, SEQUENCE_LENGTH, FEATURES_PER_FRAME)
            
            # Fazer predição
            predictions = model.predict(sequencia, verbose=0)[0]
            top_3_indices = np.argsort(predictions)[-3:][::-1]
            
            # Verificar melhor predição
            melhor_idx = top_3_indices[0]
            melhor_confianca = predictions[melhor_idx]
            
            if melhor_confianca >= CONFIANCA_MINIMA:
                gesto_reconhecido = labels.get(melhor_idx, "Desconhecido")
                
                # Aplicar cooldown para evitar detecções repetidas
                if tempo_atual - ultimo_tempo_deteccao >= COOLDOWN_AFTER_DETECTION:
                    ultimo_gesto = gesto_reconhecido
                    ultimo_tempo_deteccao = tempo_atual
                    gesto_atual = gesto_reconhecido
                    confianca_atual = melhor_confianca
                    
                    # Falar o gesto
                    falar_gesto(gesto_reconhecido)
                    
                    print(f"✅ Gesto detectado: {gesto_reconhecido} ({melhor_confianca:.1%})")
                
                ultimo_tempo_predicao = tempo_atual
    
    else:
        buffer_status = f"COLETANDO ({buffer_preenchido}/{SEQUENCE_LENGTH})"
    
    # 3. Mostrar gesto detectado
    if gesto_atual:
        # Caixa de detecção
        cv2.rectangle(frame, (largura - 350, 30), (largura - 10, 150), (0, 100, 0), -1)
        cv2.rectangle(frame, (largura - 350, 30), (largura - 10, 150), (0, 255, 0), 2)
        
        cv2.putText(frame, "GESTO DETECTADO:", 
                   (largura - 340, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        cv2.putText(frame, f"{gesto_atual}", 
                   (largura - 340, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 3)
        
        cv2.putText(frame, f"Confianca: {confianca_atual:.1%}", 
                   (largura - 340, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    
    # 4. Instruções
    cv2.putText(frame, "INSTRUCOES:", (20, altura - 120), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    instrucoes = [
        "1. Execute o gesto COMPLETO da palavra",
        "2. Mantenha por 2-3 segundos",
        "3. Sistema detecta automaticamente",
        "Q = Sair  |  R = Resetar  |  ESPACO = Forcar"
    ]
    
    for i, texto in enumerate(instrucoes):
        cv2.putText(frame, texto, (20, altura - 90 + i*25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    # 5. Último gesto detectado
    if ultimo_gesto:
        cv2.putText(frame, f"Ultimo: {ultimo_gesto}", 
                   (20, altura - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
    
    # Mostrar frame
    cv2.imshow('RECONHECIMENTO DE GESTOS CONTÍNUOS - LIBRAS', frame)
    
    # Controles
    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('q'):
        break
    elif key == ord('r'):
        SEQUENCE_BUFFER.clear()
        buffer_status = "RESETADO"
        print("🔄 Buffer resetado!")
    elif key == ord('c'):
        gesto_atual = None
        print("🧹 Última detecção limpa!")
    elif key == ord(' '):  # Espaço força predição
        if buffer_preenchido >= 30:  # Mínimo 30 frames
            print("🚀 Predição forçada!")
            ultimo_tempo_predicao = 0  # Reseta cooldown

# Limpeza
cap.release()
cv2.destroyAllWindows()
holistic.close()

print("\n👋 Sistema encerrado. Obrigado por usar o tradutor de LIBRAS!")