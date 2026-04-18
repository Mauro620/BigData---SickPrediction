# Big Data — Ejercicio 1: Detección de Cáncer Histopatológico

Clasificación de imágenes histopatológicas de pulmón y colon en 5 categorías usando una CNN, con interfaz web via Gradio y notificaciones SMS via Twilio.

## Clases

| Clase | Tipo |
|---|---|
| `colon_aca` | Adenocarcinoma de Colon — Maligno |
| `colon_n` | Tejido de Colon Benigno |
| `lung_aca` | Adenocarcinoma de Pulmón — Maligno |
| `lung_n` | Tejido de Pulmón Benigno |
| `lung_scc` | Carcinoma Escamoso de Pulmón — Maligno |

## Requisitos

- Docker y Docker Compose
- Cuenta en [Kaggle](https://kaggle.com) con API token (`kaggle.json`)
- Cuenta en [Twilio](https://console.twilio.com) (opcional, para SMS)

## Configuración

### 1. Credenciales Kaggle

```bash
# Descargar kaggle.json desde kaggle.com → Settings → API → Create New Token
cp ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```

### 2. Credenciales Twilio

```bash
cp .env.example .env
# Editar .env con tus valores de console.twilio.com
```

## Uso

### Entrenar el modelo

Descarga el dataset (~1.76 GB) y entrena la CNN. El modelo se guarda en `modelo_cancer.h5`.

```bash
docker compose --profile train run --rm trainer
```

### Levantar la app

```bash
docker compose up --build
```

Abrir en el navegador: [http://localhost:7860](http://localhost:7860)

### Detener

```bash
docker compose down
```

## Estructura

```
ejercicio_1/
├── train_model.py       # Descarga dataset, prepara datos, entrena CNN
├── app.py               # Interfaz Gradio + envío SMS Twilio
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── data/                # Dataset (generado, no versionado)
    ├── lung_colon_image_set/
    └── all_classes/     # Symlinks para ImageDataGenerator
```

## Dataset

[Lung and Colon Cancer Histopathological Images](https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images) — 25,000 imágenes de 768×768px, licencia CC-BY-SA-4.0.
