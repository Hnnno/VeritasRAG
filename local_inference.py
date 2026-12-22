"""
==============================================================================
Script de Inferencia Local: Uso del Modelo Ajustado en Entornos de Bajo Recurso
==============================================================================
Soporte para dos backends de inferencia:
  A) Ollama  → más fácil, gestión automática de GPU/CPU, API REST integrada
  B) llama.cpp (via Python bindings) → más control, sin servidor externo

Requisitos mínimos de hardware para modelo 7B cuantizado a Q4_K_M:
  - RAM: 6-8 GB disponibles
  - CPU: Cualquier procesador moderno x86_64 o ARM (ej: Apple M1/M2)
  - GPU: Opcional pero mejora significativamente la velocidad
    → NVIDIA: ≥4GB VRAM (ej: GTX 1660, RTX 3060)
    → AMD: ≥6GB VRAM con ROCm
    → Apple Silicon: comparte RAM entre CPU/GPU

Instalación de dependencias:
  pip install -r requirements.txt
  # Para llama-cpp-python (backend B), ver README.md
==============================================================================
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from typing import Any

# ==============================================================================
# SECCIÓN 1: CONFIGURACIÓN DE LA INFERENCIA LOCAL
# ==============================================================================

BACKEND = "ollama"

OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL_NAME = "api-specialist"

GGUF_MODEL_PATH = "./output/gguf/api-specialist-q4_k_m.gguf"

N_GPU_LAYERS = -1
N_THREADS = 8
CONTEXT_SIZE = 2048

SYSTEM_PROMPT = """Eres un asistente especializado en integración de APIs de e-commerce.
Tu tarea es convertir instrucciones en lenguaje natural en llamadas API estructuradas.
Siempre responde con un objeto JSON válido que incluya: endpoint, method, headers y body.
Nunca añadas explicaciones adicionales fuera del JSON."""

INTERNAL_PARSE_ERROR = "JSON inválido"


# ==============================================================================
# SECCIÓN 2: CLIENTE PARA BACKEND OLLAMA
# ==============================================================================

class OllamaClient:
    """Cliente para interactuar con el servidor Ollama local."""

    def __init__(self, base_url: str = OLLAMA_BASE_URL, model: str = OLLAMA_MODEL_NAME):
        try:
            import requests
            self.requests = requests
        except ImportError:
            print("✗ Librería 'requests' no encontrada.")
            print("  Instálala con: pip install requests")
            sys.exit(1)

        self.base_url = base_url.rstrip("/")
        self.model = model
        self.session = self.requests.Session()
        self._verificar_servidor()

    def _verificar_servidor(self):
        """
        Verifica que el servidor Ollama está ejecutándose y el modelo está disponible.
        Imprime información útil de diagnóstico si hay problemas.
        """
        try:
            response = self.session.get(f"{self.base_url}/api/tags", timeout=5)
            response.raise_for_status()

            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError("La respuesta de /api/tags no es un objeto JSON.")

            modelos = payload.get("models", [])
            if not isinstance(modelos, list):
                modelos = []
            nombres_modelos = [
                m.get("name", "") for m in modelos if isinstance(m, dict)
            ]

            print(f"✓ Servidor Ollama activo en {self.base_url}")
            print(f"  Modelos disponibles: {', '.join(nombres_modelos) or 'ninguno'}")

            if not any(self.model in nombre for nombre in nombres_modelos):
                print(f"\n⚠️  El modelo '{self.model}' no está disponible en Ollama.")
                print("   Para importarlo, ejecuta:")
                print(f"   ollama create {self.model} -f ./output/gguf/Modelfile")

        except (self.requests.exceptions.RequestException, ValueError) as exc:
            print(f"✗ No se puede verificar el servidor Ollama en {self.base_url}: {exc}")
            print("  Soluciones:")
            print("  1. Instalar Ollama: https://ollama.ai/download")
            print("  2. Iniciar el servidor: ollama serve")
            print("  3. Verificar que el puerto 11434 no está bloqueado")
            print("  4. Comprobar que /api/tags responde JSON válido")
            sys.exit(1)

    def generar(
        self,
        instruccion: str,
        temperature: float = 0.1,
        max_tokens: int = 512,
        stream: bool = False,
    ) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": instruccion}
            ],
            "stream": stream,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "top_p": 0.9,
                "top_k": 40,
                "repeat_penalty": 1.1,
            }
        }

        try:
            response = self.session.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=120,
                stream=stream
            )
            response.raise_for_status()

            if stream:
                texto_completo = ""
                for line in response.iter_lines():
                    if line:
                        chunk = json.loads(line)
                        if "message" in chunk:
                            texto = chunk["message"].get("content", "")
                            print(texto, end="", flush=True)
                            texto_completo += texto
                        if chunk.get("done", False):
                            print()
                return texto_completo

            data = response.json()
            return data["message"]["content"]

        except self.requests.exceptions.Timeout:
            print("✗ Timeout: La generación tardó más de 2 minutos.")
            print("  Considera reducir max_tokens o usar un modelo más pequeño.")
            return ""
        except (self.requests.exceptions.RequestException, ValueError, KeyError, TypeError) as e:
            print(f"✗ Error en la petición a Ollama: {e}")
            return ""


# ==============================================================================
# SECCIÓN 3: CLIENTE PARA BACKEND LLAMA.CPP (SIN SERVIDOR)
# ==============================================================================

class LlamaCppClient:
    """Cliente para inferencia directa con llama-cpp-python (sin servidor)."""

    def __init__(
        self,
        model_path: str = GGUF_MODEL_PATH,
        n_gpu_layers: int = N_GPU_LAYERS,
        n_threads: int = N_THREADS,
        n_ctx: int = CONTEXT_SIZE,
        chat_format: str | None = None,
    ):
        try:
            from llama_cpp import Llama
        except ImportError:
            print("✗ Librería 'llama-cpp-python' no encontrada.")
            print("  Instalación para CPU:  pip install llama-cpp-python")
            print("  Con GPU NVIDIA:        CMAKE_ARGS='-DLLAMA_CUDA=on' pip install llama-cpp-python")
            print("  Con GPU Apple:         CMAKE_ARGS='-DLLAMA_METAL=on' pip install llama-cpp-python")
            sys.exit(1)

        import os
        if not os.path.exists(model_path):
            print(f"✗ Modelo GGUF no encontrado: {model_path}")
            print("  Ejecuta primero 'python quantize_to_gguf.py' para generar el GGUF.")
            sys.exit(1)

        print(f"Cargando modelo GGUF desde: {model_path}")
        print(f"  Capas en GPU: {n_gpu_layers} (-1=todas)")
        print(f"  Hilos CPU: {n_threads}")
        print(f"  Contexto: {n_ctx} tokens")
        print(f"  Chat format: {chat_format or 'plantilla del GGUF'}")
        print("  (La primera carga puede tardar 10-30 segundos...)")

        llama_kwargs = {
            "model_path": model_path,
            "n_gpu_layers": n_gpu_layers,
            "n_threads": n_threads,
            "n_ctx": n_ctx,
            "n_batch": 512,
            "verbose": False,
        }
        # None deja que llama.cpp use la plantilla embebida en el GGUF.
        if chat_format:
            llama_kwargs["chat_format"] = chat_format

        self.llm = Llama(**llama_kwargs)
        print("✓ Modelo cargado exitosamente")

    def generar(
        self,
        instruccion: str,
        temperature: float = 0.1,
        max_tokens: int = 512,
        stream: bool = False,
    ) -> str:
        mensajes = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": instruccion}
        ]

        respuesta = self.llm.create_chat_completion(
            messages=mensajes,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=0.9,
            top_k=40,
            repeat_penalty=1.1,
            stream=stream,
        )

        if stream:
            texto_completo = ""
            for chunk in respuesta:
                delta = chunk["choices"][0]["delta"]
                if "content" in delta:
                    texto = delta["content"]
                    print(texto, end="", flush=True)
                    texto_completo += texto
            print()
            return texto_completo

        return respuesta["choices"][0]["message"]["content"]


# ==============================================================================
# SECCIÓN 4: UTILIDADES DE EVALUACIÓN Y FORMATEO
# ==============================================================================

def _parse_error(respuesta: Any) -> dict[str, Any]:
    return {"error": INTERNAL_PARSE_ERROR, "respuesta_cruda": respuesta}


def es_error_de_parseo(respuesta_json: Any) -> bool:
    """True solo para el error interno de parseo, no para cualquier clave 'error'."""
    return (
        isinstance(respuesta_json, dict)
        and respuesta_json.get("error") == INTERNAL_PARSE_ERROR
        and "respuesta_cruda" in respuesta_json
    )


def _as_dict_or_error(parsed: Any, raw: Any) -> dict[str, Any]:
    if isinstance(parsed, dict):
        return parsed
    return _parse_error(raw)


def _extraer_primer_json(texto: str) -> Any:
    """
    Devuelve el primer valor JSON completo embebido en texto.

    Ignora corchetes de prosa que no forman un JSON válido. Si el primer
    valor parseable es una lista de objetos, se devuelve la lista para que
    el llamador la rechace en lugar de extraer el objeto interno.
    """
    decoder = json.JSONDecoder()
    for indice, caracter in enumerate(texto):
        if caracter not in "[{":
            continue
        try:
            parsed, _ = decoder.raw_decode(texto, indice)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, list) and any(isinstance(item, dict) for item in parsed):
            return parsed
    return None


def formatear_respuesta_json(respuesta: Any) -> dict:
    """
    Intenta parsear la respuesta del modelo como JSON válido.

    Acepta únicamente objetos JSON (dict). Listas, null, números y texto
    inválido se reportan como error de parseo.
    """
    if not isinstance(respuesta, str):
        return _parse_error(respuesta)

    texto = respuesta.strip()
    if not texto:
        return _parse_error(respuesta)

    try:
        return _as_dict_or_error(json.loads(texto), respuesta)
    except json.JSONDecodeError:
        pass

    extraido = _extraer_primer_json(texto)
    if isinstance(extraido, dict):
        return extraido
    if isinstance(extraido, list):
        return _parse_error(respuesta)

    if "```json" in respuesta:
        try:
            inicio_bloque = respuesta.find("```json") + 7
            fin_bloque = respuesta.find("```", inicio_bloque)
            if fin_bloque > inicio_bloque:
                parsed = json.loads(respuesta[inicio_bloque:fin_bloque].strip())
                if isinstance(parsed, dict):
                    return parsed
        except json.JSONDecodeError:
            pass

    return _parse_error(respuesta)


def evaluar_calidad_respuesta(respuesta_json: Any) -> dict:
    """
    Evalúa si la respuesta del modelo cumple con el formato esperado de la API.

    Verifica que el JSON de respuesta contiene los campos obligatorios
    definidos por el contrato de la API: endpoint, method, headers y body.
    """
    campos_obligatorios = ["endpoint", "method", "headers", "body"]
    campos_faltantes = list(campos_obligatorios)

    if not isinstance(respuesta_json, dict) or es_error_de_parseo(respuesta_json):
        return {
            "valido": False,
            "campos_faltantes": campos_faltantes,
            "metodo_valido": False,
            "endpoint_valido": False,
            "puntaje": 0.0,
        }

    campos_faltantes = [
        campo for campo in campos_obligatorios if campo not in respuesta_json
    ]

    metodos_validos = ["GET", "POST", "PUT", "PATCH", "DELETE"]
    metodo = respuesta_json.get("method", "")
    metodo_valido = isinstance(metodo, str) and metodo.upper() in metodos_validos

    endpoint = respuesta_json.get("endpoint", "")
    endpoint_valido = isinstance(endpoint, str) and endpoint.startswith("/api/")

    es_valido = (
        len(campos_faltantes) == 0 and
        metodo_valido and
        endpoint_valido
    )

    return {
        "valido": es_valido,
        "campos_faltantes": campos_faltantes,
        "metodo_valido": metodo_valido,
        "endpoint_valido": endpoint_valido,
        "puntaje": (
            (len(campos_obligatorios) - len(campos_faltantes)) / len(campos_obligatorios)
            * (1 if metodo_valido else 0.8)
            * (1 if endpoint_valido else 0.8)
        )
    }


# ==============================================================================
# SECCIÓN 5: FUNCIÓN PRINCIPAL DE DEMOSTRACIÓN
# ==============================================================================

def _crear_cliente(
    backend: str,
    ollama_url: str,
    ollama_modelo: str,
    modelo_gguf: str,
    gpu_layers: int,
    chat_format: str | None,
):
    if backend == "ollama":
        return OllamaClient(base_url=ollama_url, model=ollama_modelo)
    if backend == "llama_cpp":
        return LlamaCppClient(
            model_path=modelo_gguf,
            n_gpu_layers=gpu_layers,
            n_threads=N_THREADS,
            n_ctx=CONTEXT_SIZE,
            chat_format=chat_format,
        )
    print(f"✗ Backend desconocido: '{backend}'")
    print("  Opciones válidas: 'ollama' o 'llama_cpp'")
    sys.exit(1)


def demo_inferencia(
    backend: str = BACKEND,
    ollama_url: str = OLLAMA_BASE_URL,
    ollama_modelo: str = OLLAMA_MODEL_NAME,
    modelo_gguf: str = GGUF_MODEL_PATH,
    gpu_layers: int = N_GPU_LAYERS,
    chat_format: str | None = None,
):
    """Ejecuta una demostración de inferencia local con el modelo ajustado."""

    print("=" * 70)
    print("DEMO DE INFERENCIA LOCAL - MODELO AJUSTADO EN DOMINIO")
    print(f"Backend: {backend.upper()}")
    print("=" * 70)

    print("\nInicializando cliente de inferencia...")
    cliente = _crear_cliente(
        backend, ollama_url, ollama_modelo, modelo_gguf, gpu_layers, chat_format
    )

    casos_de_prueba = [
        {
            "descripcion": "Consulta de inventario (similar al entrenamiento)",
            "instruccion": "¿Cuántas unidades del producto SKU-7744 tenemos en el almacén de Sevilla?",
            "tipo": "conocido"
        },
        {
            "descripcion": "Creación de pedido estándar",
            "instruccion": "Genera un pedido para el cliente 45678 con 2 unidades de SKU-0011 y 5 de SKU-0022. Envío estándar a la dirección registrada.",
            "tipo": "conocido"
        },
        {
            "descripcion": "Actualización de stock de emergencia (nuevo caso)",
            "instruccion": "Por una incidencia en el proveedor, necesito bloquear temporalmente todo el stock del producto SKU-5500 en todos los almacenes. Marca los 340 artículos como en revisión de calidad.",
            "tipo": "nuevo"
        },
        {
            "descripcion": "Campaña flash de 24 horas (nuevo caso)",
            "instruccion": "Crea una promoción flash de 35% de descuento para los 10 productos más vendidos de la semana. Duración: exactamente 24 horas desde ahora. Solo para clientes con más de 2 compras anteriores.",
            "tipo": "nuevo"
        },
        {
            "descripcion": "Consulta multi-almacén (caso complejo nuevo)",
            "instruccion": "Necesito un informe del stock total de SKU-1234, SKU-5678 y SKU-9012 sumando los 5 almacenes de la península ibérica. Incluye el stock reservado y el umbral de reposición.",
            "tipo": "complejo"
        },
    ]

    resultados = []

    print(f"\n{'─' * 70}")
    print("EJECUTANDO CASOS DE PRUEBA")
    print(f"{'─' * 70}")

    for i, caso in enumerate(casos_de_prueba, 1):
        print(f"\n[{i}/{len(casos_de_prueba)}] {caso['descripcion']} [{caso['tipo'].upper()}]")
        print(f"  Instrucción: {caso['instruccion'][:80]}{'...' if len(caso['instruccion']) > 80 else ''}")
        print("  Respuesta:")

        inicio = time.time()

        respuesta_cruda = cliente.generar(
            instruccion=caso["instruccion"],
            temperature=0.1,
            max_tokens=512,
            stream=False
        )

        tiempo_generacion = time.time() - inicio

        respuesta_json = formatear_respuesta_json(respuesta_cruda)
        evaluacion = evaluar_calidad_respuesta(respuesta_json)

        if es_error_de_parseo(respuesta_json):
            print(f"  [RESPUESTA CRUDA]: {respuesta_cruda}")
        else:
            print(json.dumps(respuesta_json, ensure_ascii=False, indent=4))

        estado = "✓ VÁLIDO" if evaluacion["valido"] else "⚠ PARCIAL"
        print(f"\n  {estado} | Tiempo: {tiempo_generacion:.2f}s | Puntaje: {evaluacion['puntaje']:.0%}")

        if evaluacion["campos_faltantes"]:
            print(f"  Campos faltantes: {evaluacion['campos_faltantes']}")

        resultados.append({
            "caso": caso["descripcion"],
            "tipo": caso["tipo"],
            "valido": evaluacion["valido"],
            "puntaje": evaluacion["puntaje"],
            "tiempo_seg": tiempo_generacion
        })

    print(f"\n{'═' * 70}")
    print("RESUMEN DE LA EVALUACIÓN")
    print(f"{'═' * 70}")

    casos_validos = sum(1 for r in resultados if r["valido"])
    puntaje_promedio = sum(r["puntaje"] for r in resultados) / len(resultados)
    tiempo_promedio = sum(r["tiempo_seg"] for r in resultados) / len(resultados)

    print(f"\n  Casos válidos:     {casos_validos}/{len(resultados)} ({casos_validos/len(resultados):.0%})")
    print(f"  Puntaje promedio:  {puntaje_promedio:.0%}")
    print(f"  Tiempo promedio:   {tiempo_promedio:.2f}s por consulta")

    print("\n  Detalle por caso:")
    for r in resultados:
        estado = "✓" if r["valido"] else "⚠"
        print(f"    {estado} [{r['tipo']:8}] {r['caso'][:45]:45} {r['puntaje']:.0%} en {r['tiempo_seg']:.1f}s")

    print(f"\n{'═' * 70}")

    if puntaje_promedio >= 0.9:
        print("🎉 EXCELENTE: El modelo maneja correctamente el dominio de la API.")
        print("   Considera desplegarlo en producción.")
    elif puntaje_promedio >= 0.7:
        print("✅ BUENO: El modelo funciona bien. Algunas mejoras posibles:")
        print("   - Añadir más ejemplos de entrenamiento para casos complejos")
        print("   - Ajustar el system prompt para casos específicos que fallen")
    else:
        print("⚠️  MEJORABLE: El modelo necesita más ajuste.")
        print("   Recomendaciones:")
        print("   - Aumentar el dataset de entrenamiento (mínimo 200-500 ejemplos)")
        print("   - Aumentar --epochs en finetune_qlora.py")
        print("   - Revisar si el formato del sistema prompt coincide con el modelo base")

    print("=" * 70)


# ==============================================================================
# SECCIÓN 6: MODO INTERACTIVO (CHAT EN CONSOLA)
# ==============================================================================

def modo_interactivo(
    backend: str = BACKEND,
    ollama_url: str = OLLAMA_BASE_URL,
    ollama_modelo: str = OLLAMA_MODEL_NAME,
    modelo_gguf: str = GGUF_MODEL_PATH,
    gpu_layers: int = N_GPU_LAYERS,
    chat_format: str | None = None,
):
    """
    Inicia un chat interactivo en la consola para probar el modelo manualmente.

    Comandos especiales:
      'salir' o 'exit' → termina el chat
      'limpiar'        → limpia la pantalla
      'ayuda'          → muestra ejemplos de instrucciones
    """
    print("=" * 70)
    print("CHAT INTERACTIVO - Modelo especializado en APIs de e-commerce")
    print(f"Backend: {backend.upper()} | Escribe 'salir' para terminar")
    print("=" * 70)

    print("\nEjemplos de instrucciones:")
    print("  • 'Consulta el stock del producto SKU-1234 en Madrid'")
    print("  • 'Crea un pedido urgente para el cliente 9999 con 5 unidades de SKU-0001'")
    print("  • 'Aplica un 10% de descuento a todos los productos de la categoría libros'")
    print()

    cliente = _crear_cliente(
        backend, ollama_url, ollama_modelo, modelo_gguf, gpu_layers, chat_format
    )

    while True:
        try:
            instruccion = input("\n📝 Tu instrucción: ").strip()

            if not instruccion:
                continue

            if instruccion.lower() in ("salir", "exit", "quit"):
                print("¡Hasta luego!")
                break

            if instruccion.lower() == "ayuda":
                print("\nEjemplos de instrucciones válidas:")
                print("  1. Cancela el pedido ORD-55123 y reembolsa al método de pago original")
                print("  2. ¿Cuál es el estado del envío ES-TRK-2024-9999?")
                print("  3. Busca productos de electrónica entre 100 y 500 EUR con más de 50 reseñas")
                continue

            print("\n🤖 Llamada API generada:")

            inicio = time.time()
            respuesta = cliente.generar(instruccion, stream=True)
            tiempo = time.time() - inicio

            respuesta_json = formatear_respuesta_json(respuesta)
            if (
                not es_error_de_parseo(respuesta_json)
                and isinstance(respuesta, str)
                and not respuesta.strip().startswith("{")
            ):
                print(json.dumps(respuesta_json, ensure_ascii=False, indent=2))

            print(f"\n⏱️  Generado en {tiempo:.2f}s")

        except EOFError:
            print("\n\nFin de entrada (Ctrl+D). ¡Hasta luego!")
            break
        except KeyboardInterrupt:
            print("\n\nInterrumpido por el usuario. ¡Hasta luego!")
            break


# ==============================================================================
# PUNTO DE ENTRADA
# ==============================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inferencia local con modelo ajustado - API e-commerce specialist"
    )
    parser.add_argument(
        "--modo",
        choices=["demo", "interactivo"],
        default="demo",
        help="Modo de ejecución: 'demo' (casos de prueba automáticos) o 'interactivo' (chat)"
    )
    parser.add_argument(
        "--backend",
        choices=["ollama", "llama_cpp"],
        default=BACKEND,
        help="Backend de inferencia: 'ollama' (servidor) o 'llama_cpp' (directo)"
    )
    parser.add_argument(
        "--modelo_gguf",
        type=str,
        default=GGUF_MODEL_PATH,
        help="Ruta al archivo GGUF (solo para backend llama_cpp)"
    )
    parser.add_argument(
        "--ollama_modelo",
        type=str,
        default=OLLAMA_MODEL_NAME,
        help="Nombre del modelo en Ollama (solo para backend ollama)"
    )
    parser.add_argument(
        "--ollama_url",
        type=str,
        default=OLLAMA_BASE_URL,
        help="URL base del servidor Ollama (por defecto http://localhost:11434)"
    )
    parser.add_argument(
        "--gpu_layers",
        type=int,
        default=N_GPU_LAYERS,
        help="Capas en GPU para llama_cpp: -1=todas, 0=solo CPU"
    )
    parser.add_argument(
        "--chat_format",
        type=str,
        default=None,
        help="Formato de chat para llama_cpp (p.ej. chatml). "
             "Por defecto None: usa la plantilla embebida en el GGUF.",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return build_arg_parser().parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)

    print("\nConfiguración de inferencia:")
    print(f"  Backend:  {args.backend}")
    if args.backend == "ollama":
        print(f"  Modelo:   {args.ollama_modelo}")
        print(f"  URL:      {args.ollama_url}")
    else:
        print(f"  GGUF:     {args.modelo_gguf}")
        print(f"  GPU capas: {args.gpu_layers} (-1=todas)")
        print(f"  Hilos CPU: {N_THREADS}")
        print(f"  Chat format: {args.chat_format or 'plantilla del GGUF'}")

    kwargs = dict(
        backend=args.backend,
        ollama_url=args.ollama_url,
        ollama_modelo=args.ollama_modelo,
        modelo_gguf=args.modelo_gguf,
        gpu_layers=args.gpu_layers,
        chat_format=args.chat_format,
    )
    if args.modo == "demo":
        demo_inferencia(**kwargs)
    else:
        modo_interactivo(**kwargs)


if __name__ == "__main__":
    main()
