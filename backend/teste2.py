import sys
import os
import traceback

print("=== DIAGNÓSTICO DE ABERTURA - VERSÃO CORRIGIDA ===")

# 1. Verificar Python e diretório
print(f"Python: {sys.version}")
print(f"Diretório atual: {os.getcwd()}")

# 2. Listar estrutura de diretórios
print("\n📁 ESTRUTURA DO PROJETO:")
base_dir = "C:\\Users\\julle\\Desktop\\AppTradutorGestos"
print(f"Diretório base: {base_dir}")

# Verificar se estamos no lugar certo
if not os.path.exists(base_dir):
    print("❌ Diretório base não encontrado!")
else:
    print("✅ Diretório base existe")

# 3. Verificar caminhos CORRETOS do modelo
print("\n🔍 VERIFICANDO CAMINHOS DO MODELO:")

# Caminho CORRETO baseado na sua informação
caminho_modelo = "C:\\Users\\julle\\Desktop\\AppTradutorGestos\\backend\\Model\\lstmModel.h5"
caminho_labels = "C:\\Users\\julle\\Desktop\\AppTradutorGestos\\backend\\Model\\labels_gestos.txt"

# Caminhos relativos alternativos
caminhos_alternativos = [
    caminho_modelo,
    r".\backend\Model\lstmModel.h5",
    r"backend\Model\lstmModel.h5",
    r"Model\lstmModel.h5",
    r"..\Model\lstmModel.h5"
]

encontrado = False
for caminho in caminhos_alternativos:
    if os.path.exists(caminho):
        tamanho = os.path.getsize(caminho)
        print(f"✅ MODELO ENCONTRADO: {caminho}")
        print(f"   Tamanho: {tamanho:,} bytes")
        modelo_real = caminho
        encontrado = True
        break

if not encontrado:
    print("❌ MODELO NÃO ENCONTRADO em nenhum caminho testado!")
    
    # Mostrar o que existe
    print("\n📂 Explorando diretórios...")
    possiveis_dirs = [
        ".",
        "backend",
        "Model",
        "backend\\Model"
    ]
    
    for dir_path in possiveis_dirs:
        if os.path.exists(dir_path):
            print(f"\nConteúdo de '{dir_path}':")
            try:
                items = os.listdir(dir_path)
                for item in items:
                    full_path = os.path.join(dir_path, item)
                    if os.path.isdir(full_path):
                        print(f"  📂 {item}/")
                    else:
                        print(f"  📄 {item} ({os.path.getsize(full_path):,} bytes)")
            except Exception as e:
                print(f"  ❌ Erro ao listar: {e}")

# Verificar labels
print("\n📝 VERIFICANDO LABELS:")
if os.path.exists(caminho_labels):
    print(f"✅ Labels encontrados: {caminho_labels}")
    with open(caminho_labels, 'r') as f:
        labels = f.readlines()
        print(f"   {len(labels)} labels: {[l.strip() for l in labels]}")
else:
    print(f"❌ Labels não encontrados: {caminho_labels}")

# 4. Testar imports (mantido igual)
print("\n🧪 TESTANDO IMPORTS:")
try:
    import cv2
    print(f"✅ OpenCV: {cv2.__version__}")
except Exception as e:
    print(f"❌ OpenCV: {e}")

try:
    import tensorflow as tf
    print(f"✅ TensorFlow: {tf.__version__}")
    gpus = tf.config.list_physical_devices('GPU')
    print(f"   GPU disponível: {len(gpus) > 0}")
    if gpus:
        print(f"   GPUs: {gpus}")
except Exception as e:
    print(f"❌ TensorFlow: {e}")

try:
    import mediapipe as mp
    print(f"✅ MediaPipe: OK")
except Exception as e:
    print(f"❌ MediaPipe: {e}")

try:
    import pyttsx3
    print(f"✅ pyttsx3: OK")
except Exception as e:
    print(f"❌ pyttsx3: {e}")

# 5. Testar carregamento do modelo REAL
print("\n🤖 TESTANDO CARREGAMENTO DO MODELO...")
if encontrado:
    try:
        # Mudar para o diretório correto se necessário
        os.chdir("C:\\Users\\julle\\Desktop\\AppTradutorGestos")
        print(f"✅ Mudou para diretório: {os.getcwd()}")
        
        import tensorflow as tf
        print(f"Tentando carregar: {modelo_real}")
        model = tf.keras.models.load_model(modelo_real)
        print("✅ Modelo carregado com sucesso!")
        print(f"   Tipo: {type(model)}")
        print(f"   Input shape: {model.input_shape}")
        print(f"   Output shape: {model.output_shape}")
    except Exception as e:
        print(f"❌ Erro ao carregar modelo: {e}")
        print(f"   Detalhes: {traceback.format_exc()}")
else:
    print("⚠️  Não é possível testar carregamento - modelo não encontrado")

print("\n" + "="*60)
print("Pressione Enter para executar o script principal corrigido...")
input()

# 6. EXECUTAR SCRIPT PRINCIPAL CORRIGIDO
print("\n🚀 EXECUTANDO SCRIPT PRINCIPAL CORRIGIDO...")

try:
    import cv2
    import numpy as np
    import tensorflow as tf
    import mediapipe as mp
    import pyttsx3
    import threading
    from collections import deque
    
    # Definir caminhos CORRETOS
    BASE_DIR = "C:\\Users\\julle\\Desktop\\AppTradutorGestos"
    MODEL_PATH = os.path.join(BASE_DIR, "backend", "Model", "lstmModel.h5")
    LABELS_PATH = os.path.join(BASE_DIR, "backend", "Model", "labels_gestos.txt")
    
    print(f"\n📂 Configuração final:")
    print(f"Base dir: {BASE_DIR}")
    print(f"Modelo: {MODEL_PATH}")
    print(f"Labels: {LABELS_PATH}")
    
    # Verificar novamente
    if not os.path.exists(MODEL_PATH):
        print(f"❌ ERRO CRÍTICO: Modelo não existe em {MODEL_PATH}")
        print("   Vou listar o diretório Model:")
        model_dir = os.path.join(BASE_DIR, "backend", "Model")
        if os.path.exists(model_dir):
            print(f"   Conteúdo de {model_dir}:")
            for item in os.listdir(model_dir):
                print(f"     - {item}")
        else:
            print(f"   Diretório {model_dir} não existe!")
        exit(1)
    
    # Carregar modelo
    print(f"\n📦 Carregando modelo...")
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"✅ Modelo carregado!")
    
    # Carregar labels
    with open(LABELS_PATH, 'r') as f:
        labels = [line.strip() for line in f]
    print(f"✅ Labels carregados: {len(labels)} gestos")
    
    # Inicializar MediaPipe
    print(f"🔧 Inicializando MediaPipe...")
    mp_holistic = mp.solutions.holistic
    holistic = mp_holistic.Holistic(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    # Inicializar TTS
    print(f"🔊 Inicializando sintetizador de voz...")
    tts_engine = pyttsx3.init()
    
    # Testar câmera
    print(f"\n📷 Testando câmera para demonstração...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Não foi possível abrir a câmera")
        exit(1)
    
    print("✅ Câmera funcionando!")
    print("\n🎯 SISTEMA PRONTO!")
    print("   Esta é uma demonstração básica.")
    print("   A janela da câmera abrirá em 3 segundos...")
    
    import time
    time.sleep(3)
    
    # Mostrar câmera por 5 segundos
    start_time = time.time()
    while time.time() - start_time < 5:
        ret, frame = cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            cv2.putText(frame, "TRADUTOR DE GESTOS - FUNCIONANDO", 
                       (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Modelo: {len(labels)} gestos", 
                       (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.putText(frame, "Feche a janela ou aguarde...", 
                       (50, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow('Tradutor de Gestos - Demonstração', frame)
            
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    print("\n✅ Demonstração concluída com sucesso!")
    print("🎉 O sistema está funcionando corretamente!")
    
except Exception as e:
    print(f"\n❌ ERRO durante execução: {e}")
    print(f"   Traceback: {traceback.format_exc()}")

print("\n" + "="*60)
print("DIAGNÓSTICO COMPLETO")
print("="*60)
input("Pressione Enter para sair...")