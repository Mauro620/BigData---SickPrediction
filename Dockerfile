# Imagen base con TensorFlow (incluye Python 3.10 y dependencias de ML)
FROM tensorflow/tensorflow:2.13.0

# Instalar dependencias del sistema necesarias para OpenCV y Gradio
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copiar e instalar dependencias Python
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copiar el código fuente
COPY train_model.py .
COPY app.py .

# Crear directorios para datos y modelo
RUN mkdir -p /app/data /root/.kaggle

# Exponer puerto de Gradio
EXPOSE 7860

# Comando por defecto: lanzar la app Gradio
CMD ["python", "app.py"]
