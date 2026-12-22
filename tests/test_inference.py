"""Tests de evaluación y parseo JSON (sin GPU ni servidor)."""

import json

import pytest

from local_inference import (
    es_error_de_parseo,
    evaluar_calidad_respuesta,
    formatear_respuesta_json,
    parse_args,
)

VALID_API = {
    "endpoint": "/api/v2/inventory/check",
    "method": "GET",
    "headers": {"Accept": "application/json"},
    "body": {"sku": "SKU-1"},
}


def test_formatear_json_valido():
    parsed = formatear_respuesta_json(json.dumps(VALID_API))
    assert parsed["endpoint"] == "/api/v2/inventory/check"
    assert not es_error_de_parseo(parsed)


def test_formatear_json_con_texto_alrededor():
    raw = "Claro, aquí tienes:\n" + json.dumps(VALID_API) + "\nGracias."
    parsed = formatear_respuesta_json(raw)
    assert parsed["method"] == "GET"


def test_formatear_json_invalido():
    parsed = formatear_respuesta_json("esto no es json")
    assert es_error_de_parseo(parsed)


def test_formatear_json_null():
    parsed = formatear_respuesta_json("null")
    assert es_error_de_parseo(parsed)


def test_formatear_json_lista():
    parsed = formatear_respuesta_json(json.dumps([VALID_API]))
    assert es_error_de_parseo(parsed)


def test_formatear_lista_envuelta_en_texto():
    raw = "Resultado:\n" + json.dumps([VALID_API])
    parsed = formatear_respuesta_json(raw)
    assert es_error_de_parseo(parsed)


def test_formatear_json_con_corchetes_en_prosa():
    raw = "Ver nota [1] y luego:\n" + json.dumps(VALID_API)
    parsed = formatear_respuesta_json(raw)
    assert parsed["endpoint"] == VALID_API["endpoint"]
    assert not es_error_de_parseo(parsed)


def test_formatear_json_cercado_tras_corchetes():
    raw = "Refs [docs]\n```json\n" + json.dumps(VALID_API) + "\n```"
    parsed = formatear_respuesta_json(raw)
    assert parsed["method"] == "GET"


def test_formatear_respuesta_no_string():
    parsed = formatear_respuesta_json(None)
    assert es_error_de_parseo(parsed)


def test_json_valido_con_clave_error_no_es_error_interno():
    payload = {"error": "sku_not_found", "endpoint": "/api/v2/inventory/check"}
    parsed = formatear_respuesta_json(json.dumps(payload))
    assert parsed == payload
    assert not es_error_de_parseo(parsed)


def test_evaluar_respuesta_valida():
    result = evaluar_calidad_respuesta(VALID_API)
    assert result["valido"] is True
    assert result["metodo_valido"] is True
    assert result["endpoint_valido"] is True
    assert result["puntaje"] == pytest.approx(1.0)


def test_evaluar_method_no_string_no_lanza():
    payload = dict(VALID_API)
    payload["method"] = 123
    result = evaluar_calidad_respuesta(payload)
    assert result["valido"] is False
    assert result["metodo_valido"] is False


def test_evaluar_endpoint_no_string_no_lanza():
    payload = dict(VALID_API)
    payload["endpoint"] = None
    result = evaluar_calidad_respuesta(payload)
    assert result["valido"] is False
    assert result["endpoint_valido"] is False


def test_evaluar_no_dict():
    result = evaluar_calidad_respuesta(["no", "dict"])
    assert result["valido"] is False
    assert result["puntaje"] == 0.0


def test_cli_chat_format_default_none_y_ollama_url():
    args = parse_args([])
    assert args.chat_format is None
    assert args.ollama_url == "http://localhost:11434"

    custom = parse_args(["--chat_format", "chatml", "--ollama_url", "http://127.0.0.1:11434"])
    assert custom.chat_format == "chatml"
    assert custom.ollama_url == "http://127.0.0.1:11434"
