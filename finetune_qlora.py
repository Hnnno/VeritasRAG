"""
==============================================================================
Pipeline de Ajuste Fino (Fine-Tuning) con QLoRA para LLMs de Código Abierto
Modelos compatibles: Llama 3, Qwen 2.5, Mistral, Phi-3, etc.
Objetivo: Especialización en formatos de datos industriales y llamadas a APIs
==============================================================================
Autor: Pipeline de producción - Uso en entornos con GPU limitada
Requisitos: ver requirements.txt
Versiones mínimas: Python 3.10+, transformers>=4.51, trl>=0.17, peft>=0.14
==============================================================================
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import inspect
import json
import os
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

# ==============================================================================
# SECCIÓN 1: CONFIGURACIÓN GLOBAL DEL PIPELINE
# ==============================================================================

# --- Configuración del modelo base ---
# Cambia MODEL_ID por el modelo que desees ajustar.
# Opciones recomendadas (en orden de menor a mayor tamaño):
#   - "Qwen/Qwen2.5-1.5B-Instruct"   → muy ligero, ideal para pruebas rápidas
#   - "Qwen/Qwen2.5-7B-Instruct"     → buen balance calidad/recursos
#   - "meta-llama/Meta-Llama-3-8B-Instruct" → requiere aceptar licencia en HF
#   - "mistralai/Mistral-7B-Instruct-v0.3"  → alternativa sólida sin licencia
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"

# --- Directorio de salida ---
# Aquí se guardarán los adaptadores LoRA entrenados (NO el modelo completo).
# El tamaño es mucho menor al del modelo base (típicamente < 100MB).
OUTPUT_DIR = "./output/qlora-adapter"

# --- Nombre del modelo final fusionado ---
# Después del entrenamiento, fusionamos los pesos LoRA con el modelo base.
MERGED_MODEL_DIR = "./output/merged-model"

DEFAULT_SYSTEM_PROMPT = """Eres un asistente especializado en integración de APIs de e-commerce.
Tu tarea es convertir instrucciones en lenguaje natural en llamadas API estructuradas.
Siempre responde con un objeto JSON válido que incluya: endpoint, method, headers y body.
Nunca añadas explicaciones adicionales fuera del JSON."""

ATTN_CHOICES = ("auto", "flash_attention_2", "sdpa", "eager")
GENERATION_MARKER_RE = re.compile(r"\{%-?\s*generation\s*-?%\}")


# ==============================================================================
# SECCIÓN 2: UTILIDADES TESTEABLES (sin GPU)
# ==============================================================================

def flash_attn_available() -> bool:
    """True si el paquete flash_attn se puede importar."""
    return importlib.util.find_spec("flash_attn") is not None


def resolve_attn_implementation(attn: str = "auto") -> str:
    """
    Elige la implementación de atención.

    - auto: Flash Attention 2 si está instalado; si no, SDPA.
    - flash_attention_2 / sdpa / eager: se respeta la elección explícita.
    """
    if attn not in ATTN_CHOICES:
        raise ValueError(
            f"Valor de --attn no válido: {attn!r}. "
            f"Opciones: {', '.join(ATTN_CHOICES)}"
        )
    if attn == "auto":
        return "flash_attention_2" if flash_attn_available() else "sdpa"
    if attn == "flash_attention_2" and not flash_attn_available():
        raise RuntimeError(
            "Se pidió --attn flash_attention_2 pero el paquete 'flash_attn' "
            "no está instalado. Instálalo o usa --attn auto|sdpa|eager."
        )
    return attn


def cuda_bf16_supported() -> bool:
    """Detecta soporte de bfloat16 en la GPU actual."""
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())


def checkpoint_step(path: Path | str) -> int:
    """Extrae el número de paso de un directorio checkpoint-N."""
    name = Path(path).name
    suffix = name.split("-")[-1]
    try:
        return int(suffix)
    except ValueError:
        return -1


def list_checkpoints(output_dir: str | Path) -> list[Path]:
    """Lista checkpoints ordenados numéricamente por el paso de entrenamiento."""
    root = Path(output_dir)
    if not root.is_dir():
        return []
    checkpoints = [
        path for path in root.iterdir()
        if path.is_dir() and path.name.startswith("checkpoint-")
    ]
    return sorted(checkpoints, key=checkpoint_step)


def find_last_checkpoint(output_dir: str | Path) -> str | None:
    """Devuelve la ruta del checkpoint con el mayor número de paso, o None."""
    checkpoints = [
        path for path in list_checkpoints(output_dir) if checkpoint_step(path) >= 0
    ]
    if not checkpoints:
        return None
    return str(checkpoints[-1])


def find_resume_checkpoint(output_dir: str | Path) -> str | None:
    """
    Elige el checkpoint a reanudar.

    Prioriza el más reciente por fecha de modificación para no retomar un
    entrenamiento anterior con un número de paso más alto. El paso numérico
    desempata si dos directorios tienen la misma mtime.
    """
    checkpoints = [
        path for path in list_checkpoints(output_dir) if checkpoint_step(path) >= 0
    ]
    if not checkpoints:
        return None
    latest = max(
        checkpoints,
        key=lambda path: (path.stat().st_mtime, checkpoint_step(path)),
    )
    return str(latest)


def archive_existing_checkpoints(output_dir: str | Path) -> Path | None:
    """
    Mueve checkpoints previos fuera del directorio activo.

    Una corrida nueva no debe dejar checkpoints antiguos que un `--resume`
    posterior pudiera confundir con el entrenamiento actual.
    """
    checkpoints = list_checkpoints(output_dir)
    if not checkpoints:
        return None

    from datetime import datetime

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    archive_dir = Path(output_dir) / f"previous-checkpoints-{stamp}"
    archive_dir.mkdir(parents=True, exist_ok=True)
    for checkpoint in checkpoints:
        checkpoint.rename(archive_dir / checkpoint.name)
    return archive_dir


def alpaca_to_messages(
    example: dict[str, Any],
    system_prompt: str | None = None,
) -> list[dict[str, str]]:
    """
    Convierte un ejemplo Alpaca (instruction, input, output) a mensajes de chat.

    Si `input` está vacío, el turno de usuario es solo la instrucción.
    """
    instruction = str(example.get("instruction") or "").strip()
    extra_input = str(example.get("input") or "").strip()
    output = example.get("output")
    if output is None:
        output = example.get("response")
    output_text = str(output or "").strip()

    if not instruction:
        raise ValueError("El ejemplo Alpaca no contiene 'instruction'.")
    if not output_text:
        raise ValueError("El ejemplo Alpaca no contiene 'output' ni 'response'.")

    user_content = instruction if not extra_input else f"{instruction}\n\n{extra_input}"
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_content})
    messages.append({"role": "assistant", "content": output_text})
    return messages


def example_to_messages(
    example: dict[str, Any],
    system_prompt: str | None = None,
) -> list[dict[str, str]]:
    """Normaliza un ejemplo con `messages` o formato Alpaca a una lista de mensajes."""
    raw_messages = example.get("messages")
    if raw_messages:
        if isinstance(raw_messages, str):
            raw_messages = json.loads(raw_messages)
        if not isinstance(raw_messages, list) or not raw_messages:
            raise ValueError("El campo 'messages' debe ser una lista no vacía.")
        return raw_messages
    if "instruction" in example and (
        "output" in example or "response" in example
    ):
        return alpaca_to_messages(example, system_prompt=system_prompt)
    raise ValueError(
        "Formato de dataset no soportado. Se espera 'messages' o "
        "Alpaca ('instruction', 'input', 'output')."
    )


def is_usable_training_example(
    example: dict[str, Any],
    system_prompt: str | None = None,
) -> bool:
    """True si el ejemplo se puede convertir a mensajes de entrenamiento."""
    try:
        example_to_messages(example, system_prompt=system_prompt)
        return True
    except (ValueError, json.JSONDecodeError, TypeError):
        return False


def assistant_only_loss_supported(tokenizer: Any) -> bool:
    """
    True si el tokenizer/TRL puede entrenar solo tokens del asistente.

    TRL parchea plantillas conocidas (Qwen, Llama, …). Si no hay marcadores
    `{% generation %}` ni plantilla de entrenamiento, se desactiva el flag
    para no abortar SFTTrainer después de cargar el modelo.
    """
    template = getattr(tokenizer, "chat_template", None) or ""
    if GENERATION_MARKER_RE.search(template):
        return True

    try:
        from trl import get_training_chat_template
    except ImportError:
        return False

    try:
        patched = get_training_chat_template(
            tokenizer,
            require_prefix_preservation=False,
        )
    except TypeError:
        try:
            patched = get_training_chat_template(tokenizer)
        except Exception:  # noqa: BLE001 - plantilla no soportada
            return False
    except Exception:  # noqa: BLE001 - plantilla no soportada
        return False

    return bool(patched)


def validate_training_cli(
    use_real_data: bool,
    hf_dataset: str | None,
) -> None:
    """Falla con un mensaje claro si se piden datos reales sin dataset."""
    if use_real_data and not hf_dataset:
        raise ValueError(
            "--hf_dataset es obligatorio cuando se pasa --use_real_data. "
            "Ejemplo: --use_real_data --hf_dataset tatsu-lab/alpaca"
        )


def supported_init_params(cls: type) -> set[str]:
    """Nombres de parámetros aceptados por el constructor de una clase."""
    try:
        signature = inspect.signature(cls.__init__)
    except (TypeError, ValueError):
        return set()
    names = set(signature.parameters)
    names.discard("self")
    return names


def adapt_sft_config_kwargs(
    desired: dict[str, Any],
    supported_fields: Iterable[str],
) -> dict[str, Any]:
    """
    Adapta hiperparámetros a la API instalada de SFTConfig / TrainingArguments.

    Cubre renombres habituales:
    - evaluation_strategy → eval_strategy
    - max_seq_length → max_length
    - warmup_ratio → warmup_steps (float) en transformers 5
    - logging_dir se omite si ya no existe
    """
    supported = set(supported_fields)
    adapted = dict(desired)

    if "eval_strategy" not in supported and "evaluation_strategy" in supported:
        if "eval_strategy" in adapted:
            adapted["evaluation_strategy"] = adapted.pop("eval_strategy")
    elif "evaluation_strategy" in adapted and "eval_strategy" in supported:
        adapted["eval_strategy"] = adapted.pop("evaluation_strategy")

    if "max_length" not in supported and "max_seq_length" in supported:
        if "max_length" in adapted:
            adapted["max_seq_length"] = adapted.pop("max_length")
    elif "max_seq_length" in adapted and "max_length" in supported:
        adapted["max_length"] = adapted.pop("max_seq_length")

    if "warmup_ratio" in adapted and "warmup_ratio" not in supported:
        ratio = adapted.pop("warmup_ratio")
        if "warmup_steps" in supported and "warmup_steps" not in adapted:
            adapted["warmup_steps"] = ratio

    if "logging_dir" in adapted and "logging_dir" not in supported:
        adapted.pop("logging_dir")

    if "assistant_only_loss" in adapted and "assistant_only_loss" not in supported:
        adapted.pop("assistant_only_loss")

    if supported:
        adapted = {key: value for key, value in adapted.items() if key in supported}
    return adapted


def trainer_processing_kwargs(trainer_cls: type, tokenizer: Any) -> dict[str, Any]:
    """Pasa processing_class en TRL moderno y tokenizer en versiones antiguas."""
    params = supported_init_params(trainer_cls)
    if "processing_class" in params:
        return {"processing_class": tokenizer}
    if "tokenizer" in params:
        return {"tokenizer": tokenizer}
    return {"processing_class": tokenizer}


def from_pretrained_dtype_kwargs(model_cls: type, dtype: Any) -> dict[str, Any]:
    """Usa dtype (transformers 5) o torch_dtype (transformers 4)."""
    try:
        import transformers

        major = int(str(transformers.__version__).split(".", maxsplit=1)[0])
        if major >= 5:
            return {"dtype": dtype}
    except (ImportError, ValueError):
        pass

    params = supported_init_params(model_cls)
    # from_pretrained es un classmethod; inspeccionamos la función subyacente.
    try:
        signature = inspect.signature(model_cls.from_pretrained)
        params = set(signature.parameters)
    except (TypeError, ValueError, AttributeError):
        pass
    if "dtype" in params and "torch_dtype" not in params:
        return {"dtype": dtype}
    return {"torch_dtype": dtype}


# ==============================================================================
# SECCIÓN 3: GENERACIÓN DE DATOS SINTÉTICOS DE ENTRENAMIENTO
# ==============================================================================
# Este conjunto de datos simula un caso de uso real: un sistema de IA que debe
# aprender a generar llamadas estructuradas a una API REST de comercio electrónico.
# En producción, sustituye esto por tus datos reales o un dataset de Hugging Face.

def generate_synthetic_api_dataset() -> list[dict]:
    """
    Genera ejemplos sintéticos de instrucción → respuesta en formato de chat.

    El formato utilizado sigue el estándar de ChatML, que la mayoría de los
    modelos modernos (Qwen, Llama 3, Mistral) entienden nativamente.

    Cada ejemplo contiene:
    - system: contexto del rol del asistente
    - user: instrucción del usuario (descripción en lenguaje natural)
    - assistant: respuesta esperada (llamada a API estructurada en JSON)
    """

    SYSTEM_PROMPT = DEFAULT_SYSTEM_PROMPT

    ejemplos = [
        {
            "instruction": "Quiero saber cuántas unidades del producto SKU-2847 tenemos disponibles en el almacén de Madrid.",
            "response": json.dumps({
                "endpoint": "/api/v2/inventory/check",
                "method": "GET",
                "headers": {
                    "Authorization": "Bearer {{API_TOKEN}}",
                    "Content-Type": "application/json",
                    "X-Warehouse-Region": "ES-MAD"
                },
                "body": {
                    "sku": "SKU-2847",
                    "warehouse_id": "WH_MADRID_01",
                    "include_reserved": True
                }
            }, ensure_ascii=False, indent=2)
        },
        {
            "instruction": "Crea un pedido urgente para el cliente con ID 99134. Necesita 3 unidades de SKU-1122 y 1 unidad de SKU-5566. Envío exprés a la dirección registrada.",
            "response": json.dumps({
                "endpoint": "/api/v2/orders/create",
                "method": "POST",
                "headers": {
                    "Authorization": "Bearer {{API_TOKEN}}",
                    "Content-Type": "application/json",
                    "X-Priority": "urgent"
                },
                "body": {
                    "customer_id": "99134",
                    "shipping_method": "express",
                    "use_registered_address": True,
                    "items": [
                        {"sku": "SKU-1122", "quantity": 3},
                        {"sku": "SKU-5566", "quantity": 1}
                    ],
                    "metadata": {"source": "ai_assistant", "priority": "high"}
                }
            }, ensure_ascii=False, indent=2)
        },
        {
            "instruction": "Actualiza el precio del producto SKU-3344 a 29.99 EUR. Aplica un descuento del 15% para clientes premium con nivel Gold o superior.",
            "response": json.dumps({
                "endpoint": "/api/v2/products/pricing",
                "method": "PATCH",
                "headers": {
                    "Authorization": "Bearer {{API_TOKEN}}",
                    "Content-Type": "application/json"
                },
                "body": {
                    "sku": "SKU-3344",
                    "base_price": 29.99,
                    "currency": "EUR",
                    "discounts": [
                        {
                            "type": "customer_tier",
                            "tiers": ["gold", "platinum", "diamond"],
                            "discount_percent": 15,
                            "valid_from": None,
                            "valid_until": None
                        }
                    ]
                }
            }, ensure_ascii=False, indent=2)
        },
        {
            "instruction": "El cliente pregunta por el estado de su envío con número de seguimiento ES-TRK-20241201-8847.",
            "response": json.dumps({
                "endpoint": "/api/v2/shipments/track",
                "method": "GET",
                "headers": {
                    "Authorization": "Bearer {{API_TOKEN}}",
                    "Accept": "application/json"
                },
                "body": {
                    "tracking_number": "ES-TRK-20241201-8847",
                    "include_history": True,
                    "language": "es"
                }
            }, ensure_ascii=False, indent=2)
        },
        {
            "instruction": "Procesa la devolución del pedido ORD-77823. El cliente indica que los productos llegaron dañados. Reembolso completo a la tarjeta original.",
            "response": json.dumps({
                "endpoint": "/api/v2/returns/process",
                "method": "POST",
                "headers": {
                    "Authorization": "Bearer {{API_TOKEN}}",
                    "Content-Type": "application/json",
                    "X-Return-Policy": "standard"
                },
                "body": {
                    "order_id": "ORD-77823",
                    "reason": "damaged_goods",
                    "refund_method": "original_payment",
                    "refund_full_amount": True,
                    "return_shipping_label": True,
                    "notify_customer": True,
                    "notes": "Cliente reporta daños en los productos recibidos"
                }
            }, ensure_ascii=False, indent=2)
        },
        {
            "instruction": "Busca todos los productos de la categoría 'electrónica' con precio entre 50 y 200 EUR, stock disponible mayor a 10 unidades, y ordenados por popularidad descendente.",
            "response": json.dumps({
                "endpoint": "/api/v2/products/search",
                "method": "GET",
                "headers": {
                    "Authorization": "Bearer {{API_TOKEN}}",
                    "Accept": "application/json"
                },
                "body": {
                    "category": "electronica",
                    "filters": {
                        "price_range": {"min": 50.00, "max": 200.00, "currency": "EUR"},
                        "stock": {"operator": "gt", "value": 10},
                        "status": "active"
                    },
                    "sort": {"field": "popularity", "order": "desc"},
                    "pagination": {"page": 1, "limit": 20}
                }
            }, ensure_ascii=False, indent=2)
        },
        {
            "instruction": "Ajusta el inventario del almacén de Barcelona: suma 500 unidades de SKU-9901, resta 200 de SKU-9902 por merma, y bloquea 150 unidades de SKU-9903 para reserva.",
            "response": json.dumps({
                "endpoint": "/api/v2/inventory/bulk-update",
                "method": "POST",
                "headers": {
                    "Authorization": "Bearer {{API_TOKEN}}",
                    "Content-Type": "application/json",
                    "X-Warehouse-Region": "ES-BCN"
                },
                "body": {
                    "warehouse_id": "WH_BARCELONA_01",
                    "operations": [
                        {"sku": "SKU-9901", "action": "add", "quantity": 500, "reason": "restock"},
                        {"sku": "SKU-9902", "action": "subtract", "quantity": 200, "reason": "shrinkage"},
                        {"sku": "SKU-9903", "action": "reserve", "quantity": 150, "reason": "manual_hold"}
                    ],
                    "audit_user": "{{USER_ID}}",
                    "notify_low_stock": True
                }
            }, ensure_ascii=False, indent=2)
        },
        {
            "instruction": "Crea una campaña de descuento del 20% para todos los productos de la categoría 'ropa de invierno', válida del 15 al 31 de enero, solo para nuevos clientes registrados en los últimos 6 meses.",
            "response": json.dumps({
                "endpoint": "/api/v2/campaigns/create",
                "method": "POST",
                "headers": {
                    "Authorization": "Bearer {{API_TOKEN}}",
                    "Content-Type": "application/json"
                },
                "body": {
                    "name": "Descuento Ropa Invierno - Nuevos Clientes",
                    "type": "category_discount",
                    "target_categories": ["ropa-invierno"],
                    "discount": {"type": "percentage", "value": 20},
                    "validity": {
                        "start_date": "2025-01-15T00:00:00Z",
                        "end_date": "2025-01-31T23:59:59Z"
                    },
                    "eligibility": {
                        "customer_type": "new",
                        "registration_window_days": 180
                    },
                    "combinable_with_other_offers": False,
                    "status": "draft"
                }
            }, ensure_ascii=False, indent=2)
        },
    ]

    dataset_rows = []
    for ejemplo in ejemplos:
        dataset_rows.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": ejemplo["instruction"]},
                {"role": "assistant", "content": ejemplo["response"]}
            ]
        })

    return dataset_rows


# ==============================================================================
# SECCIÓN 4: CONFIGURACIÓN DE CUANTIZACIÓN EN 4-BIT (QLoRA)
# ==============================================================================

def get_bnb_config(compute_dtype=None):
    """
    Configura la cuantización NF4 (Normal Float 4-bit) de BitsAndBytes.

    QLoRA = Quantized Low-Rank Adaptation:
    - El modelo base se carga en precisión 4-bit (ahorra ~75% de VRAM)
    - Los adaptadores LoRA se entrenan en bfloat16 o float16 según la GPU
    - Permite entrenar modelos de 7B en GPUs con ≥12GB de VRAM (ej: RTX 3060)
    """
    import torch
    from transformers import BitsAndBytesConfig

    if compute_dtype is None:
        compute_dtype = torch.bfloat16 if cuda_bf16_supported() else torch.float16

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )


# ==============================================================================
# SECCIÓN 5: CONFIGURACIÓN DE LOS ADAPTADORES LORA
# ==============================================================================

def get_lora_config(lora_rank: int = 16, lora_alpha: int | None = None):
    """
    Configura los adaptadores LoRA (Low-Rank Adaptation).

    Convención: alpha = 2*r salvo que se indique otro valor.
    """
    from peft import LoraConfig, TaskType

    if lora_alpha is None:
        lora_alpha = lora_rank * 2

    return LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        target_modules="all-linear",
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
    )


# ==============================================================================
# SECCIÓN 6: CONFIGURACIÓN DE LOS HIPERPARÁMETROS DE ENTRENAMIENTO
# ==============================================================================

def get_training_config(
    output_dir: str,
    num_train_epochs: float = 3,
    learning_rate: float = 2e-4,
    max_length: int = 2048,
    use_bf16: bool | None = None,
    assistant_only_loss: bool = True,
):
    """
    Define los hiperparámetros del proceso de entrenamiento supervisado (SFT).

    Compatible con SFTConfig moderno (eval_strategy, max_length,
    assistant_only_loss) y con APIs anteriores mediante adapt_sft_config_kwargs.
    """
    from trl import SFTConfig

    if use_bf16 is None:
        use_bf16 = cuda_bf16_supported()

    logs_dir = str(Path(output_dir) / "logs")
    os.environ.setdefault("TENSORBOARD_LOGGING_DIR", logs_dir)

    desired = {
        "output_dir": output_dir,
        "logging_dir": logs_dir,
        "report_to": "none",
        "num_train_epochs": num_train_epochs,
        "learning_rate": learning_rate,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.03,
        "per_device_train_batch_size": 2,
        "per_device_eval_batch_size": 2,
        "gradient_accumulation_steps": 8,
        "gradient_checkpointing": True,
        "bf16": bool(use_bf16),
        "fp16": not bool(use_bf16),
        "optim": "paged_adamw_32bit",
        "weight_decay": 0.001,
        "max_grad_norm": 0.3,
        "max_length": max_length,
        "packing": False,
        "save_steps": 50,
        "eval_steps": 50,
        "logging_steps": 10,
        "eval_strategy": "steps",
        "save_total_limit": 3,
        "load_best_model_at_end": True,
        "assistant_only_loss": assistant_only_loss,
    }

    supported = supported_init_params(SFTConfig)
    # dataclass fields are more reliable than __init__ signature for configs
    dataclass_fields = getattr(SFTConfig, "__dataclass_fields__", None)
    if dataclass_fields:
        supported = set(dataclass_fields)

    kwargs = adapt_sft_config_kwargs(desired, supported)
    return SFTConfig(**kwargs)


# ==============================================================================
# SECCIÓN 7: FUNCIÓN PRINCIPAL DE ENTRENAMIENTO
# ==============================================================================

def _prepare_hf_dataset(hf_dataset_name: str, system_prompt: str | None = None):
    """Carga un dataset HF y lo normaliza a la columna `messages`."""
    from datasets import load_dataset

    dataset = load_dataset(hf_dataset_name, split="train")
    original_size = len(dataset)

    dataset = dataset.filter(
        lambda example: is_usable_training_example(example, system_prompt=system_prompt)
    )
    skipped = original_size - len(dataset)
    if skipped:
        print(f"   Se omitieron {skipped} ejemplos vacíos o con formato inválido.")
    if len(dataset) == 0:
        raise ValueError(
            f"El dataset '{hf_dataset_name}' no contiene ejemplos utilizables "
            "tras filtrar filas vacías o inválidas."
        )

    def _map_example(example):
        return {
            "messages": example_to_messages(example, system_prompt=system_prompt)
        }

    dataset = dataset.map(_map_example, remove_columns=dataset.column_names)
    return dataset.train_test_split(test_size=0.1, seed=42)


def train(
    model_id: str = MODEL_ID,
    output_dir: str = OUTPUT_DIR,
    merged_dir: str = MERGED_MODEL_DIR,
    use_synthetic_data: bool = True,
    hf_dataset_name: str | None = None,
    resume: bool = False,
    attn: str = "auto",
    trust_remote_code: bool = False,
    num_train_epochs: float = 3,
    learning_rate: float = 2e-4,
    lora_rank: int = 16,
    max_length: int = 2048,
    system_prompt: str | None = None,
):
    """
    Función principal que orquesta todo el pipeline de ajuste fino.

    Flujo de ejecución:
    1. Carga y prepara el dataset
    2. Inicializa el tokenizador
    3. Carga el modelo base en 4-bit (QLoRA)
    4. Entrena con SFTTrainer (PEFT vía peft_config, sin doble wrapping)
    5. Guarda los adaptadores LoRA entrenados
    6. Fusiona LoRA con el modelo base y guarda el modelo completo
    """
    import torch
    from datasets import Dataset
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTTrainer

    print("=" * 70)
    print("INICIANDO PIPELINE DE AJUSTE FINO CON QLORA")
    print(f"Modelo base: {model_id}")
    print(f"Directorio de salida: {output_dir}")
    print("=" * 70)

    print("\n[1/7] Preparando dataset de entrenamiento...")

    if use_synthetic_data:
        raw_data = generate_synthetic_api_dataset()
        split_idx = int(len(raw_data) * 0.8)
        train_data = raw_data[:split_idx]
        eval_data = raw_data[split_idx:]

        train_dataset = Dataset.from_list(train_data)
        eval_dataset = Dataset.from_list(eval_data)
        print(f"   Dataset sintético: {len(train_data)} entrenamiento, {len(eval_data)} validación")
    else:
        validate_training_cli(use_real_data=True, hf_dataset=hf_dataset_name)
        split = _prepare_hf_dataset(hf_dataset_name, system_prompt=system_prompt)
        train_dataset = split["train"]
        eval_dataset = split["test"]
        print(f"   Dataset HF '{hf_dataset_name}': {len(train_dataset)} train, {len(eval_dataset)} eval")

    print(f"\n[2/7] Cargando tokenizador desde '{model_id}'...")

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=trust_remote_code,
        padding_side="right",
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    try:
        sample_text = tokenizer.apply_chat_template(
            train_dataset[0]["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        print(f"   Ejemplo de texto formateado:\n{sample_text[:300]}...")
    except Exception as exc:  # noqa: BLE001 - solo es un preview
        print(f"   No se pudo previsualizar la plantilla de chat: {exc}")

    print(f"\n[3/7] Cargando modelo base en 4-bit desde '{model_id}'...")
    print("   (Esto puede tardar varios minutos la primera vez...)")

    use_bf16 = cuda_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    attn_implementation = resolve_attn_implementation(attn)
    print(f"   Precisión de cómputo: {'bf16' if use_bf16 else 'fp16'}")
    print(f"   Atención: {attn_implementation}")

    bnb_config = get_bnb_config(compute_dtype=compute_dtype)
    dtype_kwargs = from_pretrained_dtype_kwargs(AutoModelForCausalLM, compute_dtype)

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=trust_remote_code,
        attn_implementation=attn_implementation,
        **dtype_kwargs,
    )

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    print(f"   Modelo cargado. Parámetros totales: {model.num_parameters():,}")

    print("\n[4/7] Configurando adaptadores LoRA (vía SFTTrainer.peft_config)...")
    lora_config = get_lora_config(lora_rank=lora_rank)

    print("\n[5/7] Configurando SFTTrainer...")

    use_assistant_only_loss = assistant_only_loss_supported(tokenizer)
    if use_assistant_only_loss:
        print("   Pérdida solo sobre tokens del asistente: activada")
    else:
        print(
            "   Pérdida solo sobre tokens del asistente: desactivada "
            "(la plantilla de chat no es compatible)"
        )

    training_config = get_training_config(
        output_dir,
        num_train_epochs=num_train_epochs,
        learning_rate=learning_rate,
        max_length=max_length,
        use_bf16=use_bf16,
        assistant_only_loss=use_assistant_only_loss,
    )

    trainer_kwargs = {
        "model": model,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "args": training_config,
        "peft_config": lora_config,
    }
    trainer_kwargs.update(trainer_processing_kwargs(SFTTrainer, tokenizer))
    trainer = SFTTrainer(**trainer_kwargs)

    if hasattr(trainer.model, "print_trainable_parameters"):
        trainer.model.print_trainable_parameters()

    print("\n[6/7] Iniciando entrenamiento...")
    print("   Monitorea las métricas en la consola.")

    last_checkpoint = None
    if resume:
        last_checkpoint = find_resume_checkpoint(output_dir)
        if last_checkpoint:
            print(f"   Reanudando desde checkpoint: {last_checkpoint}")
        else:
            print("   --resume activo, pero no hay checkpoints previos. Entrenando desde cero.")
    else:
        archived = archive_existing_checkpoints(output_dir)
        if archived:
            print(
                f"   Checkpoints de una corrida anterior movidos a '{archived}'. "
                "Esta ejecución empieza desde cero; usa --resume para continuar."
            )

    train_result = trainer.train(resume_from_checkpoint=last_checkpoint)

    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)

    print("\n   Entrenamiento completado:")
    print(f"   - Pérdida final: {metrics.get('train_loss', 'N/A'):.4f}")
    print(f"   - Tiempo total: {metrics.get('train_runtime', 0)/60:.1f} minutos")

    print(f"\n[7/7] Guardando adaptadores LoRA en '{output_dir}'...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    print("   Adaptadores LoRA guardados exitosamente.")
    print(f"   Tamaño aproximado: <100MB (vs {'>10GB' if '7B' in model_id else '>3GB'} del modelo completo)")

    print("\n[BONUS] Fusionando adaptadores LoRA con el modelo base...")
    print("   Cargando modelo base en 16-bit para fusión (requiere más RAM)...")

    del trainer
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    merge_dtype = torch.bfloat16 if use_bf16 else torch.float16
    merge_dtype_kwargs = from_pretrained_dtype_kwargs(AutoModelForCausalLM, merge_dtype)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="cpu",
        trust_remote_code=trust_remote_code,
        **merge_dtype_kwargs,
    )

    peft_model = PeftModel.from_pretrained(base_model, output_dir)

    print("   Fusionando pesos (esto puede tardar unos minutos)...")
    merged_model = peft_model.merge_and_unload()

    os.makedirs(merged_dir, exist_ok=True)
    merged_model.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)

    print(f"   ✓ Modelo fusionado guardado en '{merged_dir}'")
    print("   Listo para convertir a GGUF con el script de cuantización.")

    print("\n" + "=" * 70)
    print("PIPELINE DE AJUSTE FINO COMPLETADO EXITOSAMENTE")
    print("=" * 70)
    print("\nPróximos pasos:")
    print("  1. Ejecuta 'python quantize_to_gguf.py' para convertir a GGUF/INT4")
    print("  2. Ejecuta 'python local_inference.py' para probar la inferencia local")
    print("=" * 70)


# ==============================================================================
# PUNTO DE ENTRADA
# ==============================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pipeline de ajuste fino QLoRA para LLMs de código abierto"
    )
    parser.add_argument(
        "--model_id",
        type=str,
        default=MODEL_ID,
        help="ID del modelo en Hugging Face Hub (ej: 'Qwen/Qwen2.5-7B-Instruct')",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=OUTPUT_DIR,
        help="Directorio de salida para los adaptadores LoRA",
    )
    parser.add_argument(
        "--merged_dir",
        type=str,
        default=MERGED_MODEL_DIR,
        help="Directorio para el modelo base fusionado con LoRA",
    )
    parser.add_argument(
        "--hf_dataset",
        type=str,
        default=None,
        help="Nombre del dataset en HF Hub (obligatorio con --use_real_data)",
    )
    parser.add_argument(
        "--use_real_data",
        action="store_true",
        help="Usar dataset real de HF Hub en lugar de datos sintéticos",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reanudar desde el último checkpoint numérico en --output_dir",
    )
    parser.add_argument(
        "--attn",
        choices=ATTN_CHOICES,
        default="auto",
        help="Implementación de atención: auto (FA2 si existe, si no SDPA), "
             "flash_attention_2, sdpa o eager",
    )
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="Permitir código remoto de Hugging Face (desactivado por defecto)",
    )
    parser.add_argument(
        "--epochs",
        type=float,
        default=3,
        help="Número de épocas de entrenamiento",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=2e-4,
        help="Tasa de aprendizaje inicial",
    )
    parser.add_argument(
        "--lora_rank",
        type=int,
        default=16,
        help="Rango r de los adaptadores LoRA (alpha = 2*r)",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=2048,
        help="Longitud máxima de secuencia en tokens",
    )
    parser.add_argument(
        "--system_prompt",
        type=str,
        default=None,
        help="System prompt opcional al convertir datasets Alpaca. "
             "Por defecto no se inyecta ninguno.",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        validate_training_cli(args.use_real_data, args.hf_dataset)
    except ValueError as exc:
        parser.error(str(exc))
    return args


if __name__ == "__main__":
    import torch

    args = parse_args()

    if not torch.cuda.is_available():
        print("⚠️  ADVERTENCIA: No se detectó GPU CUDA.")
        print("   El entrenamiento en CPU es posible pero muy lento.")
        print("   Recomendado: GPU con ≥12GB VRAM (ej: RTX 3060 Ti, A100)")
    else:
        gpu_name = torch.cuda.get_device_name(0)
        gpu_vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"✓ GPU detectada: {gpu_name} ({gpu_vram:.1f} GB VRAM)")

    train(
        model_id=args.model_id,
        output_dir=args.output_dir,
        merged_dir=args.merged_dir,
        use_synthetic_data=not args.use_real_data,
        hf_dataset_name=args.hf_dataset if args.use_real_data else None,
        resume=args.resume,
        attn=args.attn,
        trust_remote_code=args.trust_remote_code,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        lora_rank=args.lora_rank,
        max_length=args.max_length,
        system_prompt=args.system_prompt,
    )
