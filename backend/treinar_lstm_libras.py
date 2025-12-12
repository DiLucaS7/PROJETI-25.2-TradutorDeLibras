import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.metrics import confusion_matrix, classification_report

# Configurações
DATA_DIR = r".\backend\data\SEQUENCIAS_LIBRAS"
MODEL_PATH = r".\backend\Model\lstmModel.h5"
LABELS_PATH = r".\backend\Model\labels_gestos.txt"

# Criar diretórios se não existirem
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
os.makedirs(os.path.dirname(LABELS_PATH), exist_ok=True)

print("=== TREINAMENTO LSTM - VERSÃO CORRIGIDA (SEM SEABORN) ===")
print(f"📁 Dados: {DATA_DIR}")

# 1. Primeiro padronizar TODAS as sequências para mesmo tamanho
TARGET_LENGTH = 100  # Padronizar para 100 frames
print(f"🔧 Padronizando todas as sequências para {TARGET_LENGTH} frames...")

def padronizar_sequencia(seq, target_length=TARGET_LENGTH):
    """Padroniza uma sequência para tamanho fixo"""
    frames, features = seq.shape
    
    if frames > target_length:
        # Se muito longo: amostragem uniforme
        indices = np.linspace(0, frames-1, target_length, dtype=int)
        seq_pad = seq[indices]
    elif frames < target_length:
        # Se muito curto: repetir último frame
        padding = np.repeat(seq[-1:], target_length - frames, axis=0)
        seq_pad = np.vstack([seq, padding])
    else:
        seq_pad = seq
    
    return seq_pad

# Carregar e padronizar sequências
sequencias_padronizadas = []
labels = []

print("📥 Carregando e padronizando sequências...")

for palavra_dir in os.listdir(DATA_DIR):
    caminho_completo = os.path.join(DATA_DIR, palavra_dir)
    
    if not os.path.isdir(caminho_completo):
        continue
    
    npy_files = [f for f in os.listdir(caminho_completo) if f.endswith('.npy')]
    
    for npy_file in npy_files:
        arquivo_path = os.path.join(caminho_completo, npy_file)
        
        try:
            sequencia = np.load(arquivo_path)
            
            # PADRONIZAR ANTES de adicionar à lista
            sequencia_pad = padronizar_sequencia(sequencia, TARGET_LENGTH)
            sequencias_padronizadas.append(sequencia_pad)
            labels.append(palavra_dir.replace("_", " "))
            
            print(f"✅ {palavra_dir}: {sequencia.shape} -> {sequencia_pad.shape}")
            
        except Exception as e:
            print(f"❌ Erro em {arquivo_path}: {e}")

if not sequencias_padronizadas:
    print("❌ Nenhuma sequência carregada!")
    exit()

# Converter para numpy array (AGORA todas têm mesmo tamanho)
X_original = np.array(sequencias_padronizadas, dtype=np.float32)
y_original = np.array(labels)

print(f"\n📊 DADOS ORIGINAIS PADRONIZADOS:")
print(f"Formato: {X_original.shape}")  # (n_sequencias, 100, 282)
print(f"Total sequências: {len(X_original)}")
print(f"Palavras únicas: {len(set(labels))}")

# Distribuição original
print("\n📈 Distribuição original:")
for palavra, count in Counter(labels).items():
    print(f"  - {palavra}: {count} sequência(s)")

# Corrigir labels (agrupar variantes de "oi")
labels_corrigidos = []
for label in labels:
    if 'oi' in label.lower():  # Se contém "oi"
        labels_corrigidos.append('oi')
    else:
        labels_corrigidos.append(label)

labels = labels_corrigidos
print(f"\n✅ Labels corrigidos: {set(labels)}")

# 2. Data Augmentation SIMPLIFICADA (sem mudar tamanhos)
def aumentar_dados_simples(X, y, fator=3):
    """Data augmentation simples que mantém tamanhos"""
    X_augmented = []
    y_augmented = []
    
    for i, (seq, label) in enumerate(zip(X, y)):
        # Adicionar original
        X_augmented.append(seq)
        y_augmented.append(label)
        
        # Criar variações
        for j in range(fator - 1):
            seq_aug = seq.copy()
            
            # Técnica 1: Ruído gaussiano leve
            if j % 3 == 0:
                ruido = np.random.normal(0, 0.01, seq.shape)
                seq_aug = seq + ruido
            
            # Técnica 2: Escala leve
            elif j % 3 == 1:
                escala = np.random.uniform(0.95, 1.05)
                seq_aug = seq * escala
            
            # Técnica 3: Deslocamento temporal (shift)
            else:
                if seq.shape[0] > 10:
                    shift = np.random.randint(-3, 4)
                    if shift > 0:
                        seq_aug = np.roll(seq, shift, axis=0)
                        seq_aug[:shift] = seq[-shift:]
                    elif shift < 0:
                        seq_aug = np.roll(seq, shift, axis=0)
                        seq_aug[shift:] = seq[:-shift]
            
            X_augmented.append(seq_aug)
            y_augmented.append(label)
    
    return np.array(X_augmented), np.array(y_augmented)

# 3. Aplicar augmentation
print(f"\n🔧 Aplicando Data Augmentation (fator 3)...")
X, y = aumentar_dados_simples(X_original, y_original, fator=3)

print(f"📊 Após aumento: {X.shape}")
print(f"   Sequências totais: {len(X)}")

# 4. Codificar labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

print(f"\n💾 Labels:")
print(f"Classes: {list(label_encoder.classes_)}")

# Salvar labels
with open(LABELS_PATH, 'w', encoding='utf-8') as f:
    for i, palavra in enumerate(label_encoder.classes_):
        f.write(f"{i}:{palavra}\n")

# 5. Verificar distribuição após aumento
print("\n📈 Distribuição após aumento:")
y_decoded = label_encoder.inverse_transform(y_encoded)
for palavra, count in Counter(y_decoded).items():
    print(f"  - {palavra}: {count} sequências")

# 6. Dividir dados MANUALMENTE (devido a poucas amostras)
print(f"\n📊 Dividindo dados manualmente...")

# Garantir que cada classe tenha pelo menos 1 amostra no treino e 1 no teste
X_train, X_test, y_train, y_test = [], [], [], []

for classe in np.unique(y_encoded):
    # Índices desta classe
    indices = np.where(y_encoded == classe)[0]
    
    if len(indices) >= 3:
        # Para classes com 3+ amostras: 2 treino, 1 teste
        np.random.shuffle(indices)
        X_train.extend(X[indices[:2]])
        y_train.extend(y_encoded[indices[:2]])
        X_test.extend(X[indices[2:3]])
        y_test.extend(y_encoded[indices[2:3]])
    elif len(indices) == 2:
        # Para classes com 2 amostras: 1 treino, 1 teste
        X_train.append(X[indices[0]])
        y_train.append(y_encoded[indices[0]])
        X_test.append(X[indices[1]])
        y_test.append(y_encoded[indices[1]])
    else:
        # Para classes com 1 amostra: vai para treino
        X_train.append(X[indices[0]])
        y_train.append(y_encoded[indices[0]])
        # Cria uma amostra sintética para teste
        seq_aug = X[indices[0]].copy()
        ruido = np.random.normal(0, 0.02, seq_aug.shape)
        X_test.append(seq_aug + ruido)
        y_test.append(y_encoded[indices[0]])

# Converter para arrays numpy
X_train = np.array(X_train)
X_test = np.array(X_test)
y_train = np.array(y_train)
y_test = np.array(y_test)

print(f"Treino: {len(X_train)} sequências ({len(np.unique(y_train))} classes)")
print(f"Teste: {len(X_test)} sequências ({len(np.unique(y_test))} classes)")

# Verificar distribuição
print("\n📈 Distribuição no treino:")
for classe, count in Counter(y_train).items():
    palavra = label_encoder.inverse_transform([classe])[0]
    print(f"  - {palavra}: {count} amostra(s)")

# 7. Modelo LSTM simplificado
print("\n🧠 Criando modelo LSTM...")

input_shape = (TARGET_LENGTH, 282)  # (100 frames, 282 features)
num_classes = len(label_encoder.classes_)

model = keras.Sequential([
    keras.layers.Input(shape=input_shape),
    
    # Camada LSTM
    keras.layers.LSTM(64, return_sequences=False),
    keras.layers.Dropout(0.3),
    
    # Camada densa
    keras.layers.Dense(32, activation='relu'),
    keras.layers.Dropout(0.2),
    
    # Saída
    keras.layers.Dense(num_classes, activation='softmax')
])

# Compilar
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("📋 Resumo do modelo:")
model.summary()

# 8. Callbacks
callbacks = [
    keras.callbacks.EarlyStopping(
        monitor='val_accuracy',
        patience=20,
        restore_best_weights=True,
        verbose=1
    ),
    keras.callbacks.ModelCheckpoint(
        MODEL_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
]

# 9. Treinar
print("\n🚀 Iniciando treinamento...")
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=50,
    batch_size=4,
    callbacks=callbacks,
    verbose=1
)

# 10. Avaliar
print("\n📈 Avaliando modelo...")
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"✅ Acurácia no teste: {test_acc:.2%}")

# 11. Salvar modelo
model.save(MODEL_PATH)
print(f"\n💾 Modelo salvo em: {MODEL_PATH}")

# 12. Matriz de confusão (versão sem seaborn)
print("\n📊 Gerando matriz de confusão...")
y_pred = np.argmax(model.predict(X_test), axis=1)

cm = confusion_matrix(y_test, y_pred)

# Versão simplificada sem seaborn
plt.figure(figsize=(8, 6))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Matriz de Confusão - Reconhecimento de LIBRAS')
plt.colorbar()
tick_marks = np.arange(len(label_encoder.classes_))
plt.xticks(tick_marks, label_encoder.classes_, rotation=45)
plt.yticks(tick_marks, label_encoder.classes_)

# Adicionar valores
thresh = cm.max() / 2.
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm[i, j],
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")

plt.tight_layout()
plt.ylabel('Verdadeiro')
plt.xlabel('Predito')
plt.savefig('confusion_matrix_libras.png', dpi=150)
plt.show()

# 13. Relatório
print("\n📋 Relatório de classificação:")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

# 14. Gráficos
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Treino', linewidth=2)
plt.plot(history.history['val_accuracy'], label='Validação', linewidth=2)
plt.title('Acurácia do Modelo')
plt.xlabel('Época')
plt.ylabel('Acurácia')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Treino', linewidth=2)
plt.plot(history.history['val_loss'], label='Validação', linewidth=2)
plt.title('Loss do Modelo')
plt.xlabel('Época')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('treinamento_libras.png', dpi=150)
plt.show()

print(f"\n{'='*70}")
print("✅ TREINAMENTO CONCLUÍDO COM SUCESSO!")
print(f"📊 Estatísticas:")
print(f"   - Total de sequências: {len(X)}")
print(f"   - Classes: {num_classes}")
print(f"   - Acurácia no teste: {test_acc:.2%}")
print(f"   - Modelo salvo: {MODEL_PATH}")
print(f"   - Labels salvas: {LABELS_PATH}")
print(f"\n🎯 Próximo passo: python reconhecer_gestos_continuos_tempo_real.py")
print(f"{'='*70}")