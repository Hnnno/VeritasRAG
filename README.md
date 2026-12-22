# Pipeline de Ajuste Fino (Fine-Tuning) con QLoRA — Guía Completa

## Descripción General

Este repositorio **no es un sistema RAG**. Es un **pipeline de fine-tuning QLoRA**
para especializar modelos de lenguaje de código abierto (Llama 3, Qwen 2.5, Mistral)
en hardware de consumo. Combina cuantización en 4 bits con adaptadores LoRA.

**Caso de uso de ejemplo:** Especializar un LLM para generar llamadas estructuradas a
una API REST de e-commerce a partir de instrucciones en lenguaje natural.

---

## Arquitectura del Pipeline

```
[Datos] → [finetune_qlora.py] → [Adaptadores LoRA] → [Modelo Fusionado]
                                                              ↓
                                               [quantize_to_gguf.py]
                                                              ↓
                                              [Modelo GGUF Q4_K_M ~4.4GB]
                                                              ↓
                                              [local_inference.py]
                                              (Ollama o llama.cpp)
```

---

## Requisitos del Sistema

### Hardware mínimo para entrenamiento (modelo 7B)
- **GPU:** NVIDIA con ≥12 GB VRAM (RTX 3060 Ti, 3080, A100, etc.)
- **RAM:** 24 GB recomendado (16 GB mínimo)
- **Almacenamiento:** 50 GB libres (modelo base + checkpoints + GGUF)

### Hardware mínimo para inferencia (modelo 7B Q4_K_M)
- **RAM:** 6-8 GB disponibles
- **CPU:** Cualquier procesador moderno x86_64 o Apple Silicon
- **GPU:** Opcional (mejora la velocidad de generación ~5-10x)

### Software
- **Python 3.10+**
- CUDA 11.8+ (para GPU NVIDIA)
- `git`, `cmake` y un compilador C++ (para cuantizar con llama.cpp)

```bash
python --version

# 1) Instala PyTorch con CUDA según tu plataforma
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 2) Instala el resto de dependencias del pipeline
pip install -r requirements.txt

# Flash Attention 2 es opcional. Si no está instalado, el entrenamiento usa SDPA.
# pip install flash-attn --no-build-isolation
```

Versiones mínimas de la API de entrenamiento:

| Paquete | Mínimo | Motivo |
|---------|--------|--------|
| `transformers` | 4.51 | `eval_strategy`; en v5 `logging_dir` ya no existe |
| `trl` | 0.17 | `SFTConfig.max_length`, `processing_class`, `assistant_only_loss` |
| `peft` | 0.14 | Entrenamiento QLoRA estable |

El script adapta nombres antiguos (`evaluation_strategy`, `max_seq_length`, `tokenizer=`)
si detecta una instalación previa, pero el camino soportado es el de `requirements.txt`.

---

## Estructura de Archivos

```
.
├── finetune_qlora.py      # Script principal de entrenamiento QLoRA
├── quantize_to_gguf.py    # Conversión del modelo a formato GGUF
├── local_inference.py     # Inferencia local (Ollama / llama.cpp)
├── requirements.txt       # Dependencias del pipeline
├── tests/                 # Tests unitarios sin GPU
├── README.md              # Esta guía
└── output/
    ├── qlora-adapter/     # Adaptadores LoRA entrenados (<100 MB)
    ├── merged-model/      # Modelo fusionado en formato HuggingFace (~14 GB)
    └── gguf/
        ├── api-specialist-f16.gguf        # GGUF float16 (~14 GB, intermedio)
        ├── api-specialist-q4_k_m.gguf     # GGUF 4-bit (~4.4 GB) ← USAR ESTE
        ├── api-specialist-q8_0.gguf       # GGUF 8-bit (~7.7 GB)
        └── Modelfile                      # Configuración para Ollama
```

---

## Paso 1: Entrenamiento (finetune_qlora.py)

### Conceptos clave implementados

| Técnica | Descripción | Beneficio |
|---------|-------------|-----------|
| **QLoRA** | Cuantización 4-bit + LoRA | Entrena 7B en 12GB VRAM |
| **NF4** | Normal Float 4-bit | Mayor precisión que FP4 estándar |
| **Double Quant** | Cuantización anidada | Ahorra ~0.5 bits adicionales/parámetro |
| **Flash Attention 2** | Atención optimizada, opcional | Más rápido si `flash_attn` está instalado |
| **SDPA** | Fallback automático de atención | Funciona sin compilar Flash Attention |
| **Gradient Checkpointing** | Recalcula activaciones | Reduce VRAM ~40-60% |
| **Paged AdamW** | Optimizador paginado | Evita OOM en GPUs limitadas |
| **Assistant-only loss** | Pérdida solo en tokens del asistente | No entrena sobre el prompt |

### Ejecución básica (datos sintéticos de demostración)
```bash
python finetune_qlora.py
```

### Ejecución con modelo personalizado y dataset real
```bash
python finetune_qlora.py \
    --model_id "meta-llama/Meta-Llama-3-8B-Instruct" \
    --output_dir "./mis-adaptadores" \
    --merged_dir "./modelo-fusionado" \
    --hf_dataset "tatsu-lab/alpaca" \
    --use_real_data \
    --epochs 3 \
    --learning_rate 2e-4 \
    --lora_rank 16 \
    --attn auto
```

`--hf_dataset` es obligatorio junto con `--use_real_data`. Se aceptan datasets con
columna `messages` y datasets Alpaca (`instruction`, `input`, `output`).
Las filas Alpaca vacías se omiten. No se inyecta el system prompt de e-commerce
salvo que pases `--system_prompt`.

Por seguridad, `trust_remote_code` está desactivado. Actívalo solo si el modelo lo exige:

```bash
python finetune_qlora.py --trust_remote_code
```

Para reanudar un entrenamiento interrumpido (nunca ocurre en silencio):

```bash
python finetune_qlora.py --resume --output_dir "./output/qlora-adapter"
```

Si lanzas una corrida nueva en el mismo `--output_dir`, los `checkpoint-*`
anteriores se archivan en `previous-checkpoints-*` para que un `--resume`
posterior no retome un entrenamiento distinto.

### Parámetros LoRA recomendados por tamaño de dataset

| Dataset | r (rank) | lora_alpha | dropout | epochs |
|---------|----------|------------|---------|--------|
| <500 ejemplos | 8 | 16 | 0.05 | 5 |
| 500-5K ejemplos | 16 | 32 | 0.05 | 3 |
| 5K-50K ejemplos | 32 | 64 | 0.1 | 2 |
| >50K ejemplos | 64 | 128 | 0.1 | 1 |

`--lora_rank` fija `r` y usa `alpha = 2*r`.

### Monitoreo del entrenamiento
```bash
# Opcional: conectar a Weights & Biases para visualización de métricas
pip install wandb
wandb login
# Cambia report_to="none" a report_to="wandb" en get_training_config()
```

---

## Paso 2: Cuantización (quantize_to_gguf.py)

### Comparativa de formatos GGUF

| Formato | Bits/param | Tamaño (7B) | RAM mínima | Pérdida calidad |
|---------|-----------|-------------|------------|-----------------|
| F16 | 16 | ~14 GB | 16 GB | Ninguna |
| Q8_0 | 8.5 | ~7.7 GB | 10 GB | Mínima (<1%) |
| **Q4_K_M** | **4.8** | **~4.4 GB** | **6 GB** | **Baja (~3%)** |
| Q4_0 | 4.5 | ~4.1 GB | 6 GB | Moderada (~5%) |
| Q3_K_M | 3.9 | ~3.5 GB | 5 GB | Alta (~8%) |

**Recomendación:** Q4_K_M para uso general, Q8_0 si tienes RAM suficiente.

La cuantización compila `llama-quantize` con CMake:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-quantize -j
```

Solo se instalan las dependencias de conversión (`requirements/requirements-convert_hf_to_gguf.txt`),
sin pisar PyTorch CUDA ni `transformers` si ya están instalados.

Si `./llama.cpp` ya existe y `git pull` falla (máquina offline), el script avisa y sigue
con la copia local. Si no se genera ningún GGUF cuantizado, termina con código distinto de 0.

### Ejecución
```bash
python quantize_to_gguf.py \
    --merged_dir ./output/merged-model \
    --output_dir ./output/gguf \
    --quant-types Q4_K_M Q8_0
```

---

## Paso 3: Inferencia Local (local_inference.py)

### Opción A: Ollama (recomendado para la mayoría de usuarios)

```bash
# 1. Instalar Ollama
# Linux/macOS: curl -fsSL https://ollama.ai/install.sh | sh
# Windows: descargar desde https://ollama.ai/download

# 2. Importar el modelo ajustado
ollama create api-specialist -f ./output/gguf/Modelfile

# 3. Probar el modelo
ollama run api-specialist "Consulta el stock del SKU-1234 en Madrid"

# 4. Usar la API REST (en otra terminal)
curl http://localhost:11434/api/chat -d '{
  "model": "api-specialist",
  "messages": [{"role": "user", "content": "Crea un pedido para cliente 99134"}],
  "stream": false
}'

# 5. Ejecutar el script de demo
python local_inference.py --backend ollama --modo demo --ollama_url http://localhost:11434

# 6. Modo interactivo
python local_inference.py --backend ollama --modo interactivo
```

### Opción B: llama-cpp-python (sin servidor externo)

```bash
# Instalar con soporte GPU NVIDIA
CMAKE_ARGS="-DLLAMA_CUDA=on" pip install llama-cpp-python --force-reinstall

# Instalar para CPU puro
pip install llama-cpp-python

# Ejecutar demo. Por defecto se usa la plantilla de chat embebida en el GGUF.
python local_inference.py \
    --backend llama_cpp \
    --modelo_gguf ./output/gguf/api-specialist-q4_k_m.gguf \
    --gpu_layers -1 \
    --modo demo

# Forzar ChatML solo si el GGUF no trae plantilla
python local_inference.py --backend llama_cpp --chat_format chatml
```

---

## Preparar tus Propios Datos de Entrenamiento

### Formato conversacional (`messages`)

```python
{
    "messages": [
        {"role": "system", "content": "Tu instrucción de sistema aquí"},
        {"role": "user", "content": "Pregunta o instrucción del usuario"},
        {"role": "assistant", "content": "Respuesta esperada del modelo"}
    ]
}
```

### Formato Alpaca

También se acepta:

```python
{
    "instruction": "Crea un pedido para el cliente 123",
    "input": "",
    "output": "{\"endpoint\": \"/api/v2/orders/create\", ...}"
}
```

El script lo convierte internamente a `messages`.

### Generación con Claude API (para datasets sintéticos a escala)

```python
import json
import anthropic

client = anthropic.Anthropic()

def generar_ejemplo(categoria: str, accion: str) -> dict:
    prompt = f"""Genera un ejemplo de entrenamiento para un asistente de API REST.
    Categoría: {categoria}
    Acción: {accion}

    Responde SOLO con JSON en este formato:
    {{"instruccion": "...", "llamada_api": {{...}}}}"""

    mensaje = client.messages.create(
        model="claude-opus-4-6",
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}]
    )
    ejemplo = json.loads(mensaje.content[0].text)
    return {
        "messages": [
            {"role": "user", "content": ejemplo["instruccion"]},
            {"role": "assistant", "content": json.dumps(ejemplo["llamada_api"], ensure_ascii=False)},
        ]
    }
```

### Datasets públicos recomendados en Hugging Face

```bash
# Instrucciones de código Python (18K ejemplos, formato Alpaca)
iamtarun/python_code_instructions_18k_alpaca

# Seguimiento de instrucciones general (52K ejemplos, base Alpaca)
tatsu-lab/alpaca

# Llamadas a funciones/APIs (alta calidad)
glaiveai/glaive-function-calling-v2
```

---

## Tests

Los tests unitarios no requieren GPU:

```bash
pip install ruff pytest requests
ruff check .
pytest -q
```

---

## Solución de Problemas Comunes

### Error: CUDA out of memory
```bash
python finetune_qlora.py --max_length 1024
# También puedes bajar el batch en get_training_config():
# per_device_train_batch_size = 1
# gradient_accumulation_steps = 16
```

### El modelo genera JSON inválido después del ajuste fino
- Aumentar los ejemplos de entrenamiento (mínimo 200 ejemplos de calidad)
- Reducir la temperatura de inferencia a 0.05-0.1
- Verificar que el system prompt de entrenamiento coincide con el de inferencia

### Ollama no reconoce el modelo
```bash
# Verificar que el path en el Modelfile es absoluto y correcto
cat ./output/gguf/Modelfile
# Reimportar el modelo
ollama rm api-specialist
ollama create api-specialist -f ./output/gguf/Modelfile
```

### Baja velocidad de inferencia en CPU
```bash
# Usar más hilos en llama.cpp (no más que núcleos físicos)
python local_inference.py --backend llama_cpp --gpu_layers 0
# Editar N_THREADS = número_de_nucleos_fisicos en local_inference.py
```

### Flash Attention 2 no está instalado
No hace falta. Con `--attn auto` (valor por defecto) el script usa SDPA.
Pasa `--attn flash_attention_2` solo si `flash_attn` está instalado.

---

## Referencias y Recursos

- **QLoRA original:** Dettmers et al. (2023) — https://arxiv.org/abs/2305.14314
- **LoRA:** Hu et al. (2021) — https://arxiv.org/abs/2106.09685
- **PEFT Library:** https://github.com/huggingface/peft
- **TRL Library:** https://github.com/huggingface/trl
- **llama.cpp:** https://github.com/ggml-org/llama.cpp
- **Ollama:** https://ollama.ai
- **Qwen 2.5 Models:** https://huggingface.co/Qwen
- **Llama 3 Models:** https://huggingface.co/meta-llama
