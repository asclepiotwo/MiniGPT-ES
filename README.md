# MiniGPT-ES Studio

LLM pequeño en **español entrenado desde cero** en PyTorch (arquitectura Transformer Decoder-only), entrenable en **Google Colab (GPU T4)** y ejecutable en **CPU local** con una interfaz web oscura minimalista, streaming SSE token a token y panel interactivo de **Rayos X / Debug**.

---

## Estructura del proyecto

```text
MiniGPT-EStudio/
├── model/
│   ├── gpt.py           # Transformer Decoder-only (presets small ~12.3M y tiny), Top-K y pesos de atención
│   └── tokenizer.py     # Tokenizador BPE en español (vocab 4096, tildes/ñ, tokens especiales)
├── training/
│   └── train.py         # Motor de entrenamiento pretrain + SFT (loss masking -100, AdamW, cosine LR, AMP)
├── notebooks/
│   └── train_colab.ipynb # Cuaderno listo para Google Colab (T4) con Wikipedia ES + OpenAssistant/oasst1
├── server/
│   └── app.py           # API FastAPI en CPU + SSE (/api/chat/stream) + Modo Demo + archivos estáticos
├── web/
│   ├── index.html       # Interfaz web en español (sin Node/npm/build)
│   ├── styles.css       # Tema oscuro minimalista
│   └── app.js           # Streaming SSE, tokens clicables e inspector Top-5 / consola de logs
├── checkpoints/         # Coloca aquí checkpoint.pt y tokenizer.json entrenados
├── tests/               # Suite pytest (modelo, tokenizador, entrenamiento y servidor)
└── requirements.txt
```

---

## Instalación local

```bash
python -m venv .venv
# En Windows PowerShell:
.venv\Scripts\Activate.ps1
# En Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

---

## Ejecutar toda la suite de tests

Con el entorno virtual activado (o directamente con `.venv\Scripts\pytest -v` en Windows):

```bash
pytest -v
```

La suite cubre:
1. Tokenizador BPE en español (`tests/test_tokenizer.py`): tildes, diéresis, `ñ`, `¿¡`, tokens especiales y guardado/recarga.
2. Modelo `MiniGPT` (`tests/test_model.py`): presets `small` y `tiny`, formas de tensores, máscara causal estricta, Top-5 y streaming.
3. Motor de entrenamiento (`tests/test_training.py`): *loss masking* (`-100`) en SFT, warmup + cosine decay, smoke test en CPU (`pretrain` -> checkpoint -> `sft`) y estructura del notebook.
4. Backend FastAPI (`tests/test_server.py`): archivos estáticos, Modo Demo, `POST /api/reload` y streaming SSE con payload de Rayos X.

---

## Arrancar el servidor local en CPU

```bash
uvicorn server.app:app --reload
```

Abre en tu navegador: [http://127.0.0.1:8000](http://127.0.0.1:8000)

- Si `checkpoints/checkpoint.pt` y `checkpoints/tokenizer.json` aún no existen, el servidor arranca automáticamente en **Modo Demo** (preset `tiny` con pesos aleatorios) para que puedas probar el chat en streaming, los sliders y el panel de **Rayos X** al instante.
- Haz clic en cualquier token generado en la respuesta para fijar el inspector **Top-5** en las probabilidades exactas de ese paso.

---

## Entrenar desde cero en Google Colab (GPU T4)

1. Sube el proyecto a Colab (o comprímelo como `MiniGPT-EStudio.zip` y súbelo al entorno `/content`) y abre [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb).
2. Selecciona **Entorno de ejecución -> Cambiar tipo de entorno -> GPU T4**.
3. Ejecuta las celdas en orden:
   - Descarga un subconjunto de Wikipedia en español (`wikimedia/wikipedia`, `20231101.es`) y diálogos en español de `OpenAssistant/oasst1` (`lang == "es"`).
   - Entrena el tokenizador BPE en español (`vocab_size=4096`).
   - Ejecuta `pretrain` y luego `sft` llamando a `training/train.py` con `torch.amp` (fp16).
   - Grafica las curvas de *loss*, prueba prompts en español y descarga `minigpt_es_artifacts.zip`.
4. Extrae `checkpoint.pt` y `tokenizer.json` dentro de la carpeta `checkpoints/` de tu repositorio local.
5. Pulsa **Recargar checkpoint** en la barra superior de la web (o llama a `POST /api/reload`) para pasar de **Modo Demo** a **Entrenado** sin reiniciar el servidor.
