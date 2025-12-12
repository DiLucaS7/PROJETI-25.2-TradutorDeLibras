# teste_compat.py
import tensorflow as tf
import mediapipe as mp
import cv2
import numpy as np
import sys

print("=" * 60)
print("VERIFICAÇÃO PARA APPTRADUTORGESTOS")
print("=" * 60)
print(f"Python: {sys.version}")
print(f"TensorFlow: {tf.__version__}")
print(f"MediaPipe: {mp.__version__}")
print(f"OpenCV: {cv2.__version__}")
print(f"NumPy: {np.__version__}")
print("-" * 60)

# Verificar GPU
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"✅ GPU DETECTADA: {len(gpus)} dispositivo(s)")
    for gpu in gpus:
        print(f"   - {gpu}")
else:
    print("⚠️  Nenhuma GPU detectada (modo CPU)")
    
print("=" * 60)