from __future__ import annotations

import argparse
import copy
import json
import logging
import re
import sys
import unicodedata
import warnings
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

import pypdfium2 as pdfium
from pydantic import BaseModel, ConfigDict, ValidationError
from PIL import Image, ImageOps, UnidentifiedImageError

OCR_PROMPT = "Text Recognition:"

LOGGER = logging.getLogger("atpve_extractor")


RELEVANT_FIELD_GROUPS = (
    "documento",
    "dados_veiculo",
    "dados_vendedor",
    "dados_comprador",
    "dados_venda",
)


SCHEMA_TEMPLATE = {
    "success": "FALSE",
    "documento": {
        "numero_atpve": None,
        "numero_crv": None,
        "codigo_seguranca_crv": None,
        "data_emissao_crv": None,
    },
    "dados_veiculo": {
        "placa": None,
        "renavam": None,
        "chassi": None,
        "marca_modelo_versao": None,
        "cor_predominante": None,
        "categoria": None,
        "ano_fabricacao": None,
        "ano_modelo": None,
        "hodometro": None,
    },
    "dados_vendedor": {
        "tipo_pessoa": None,
        "cpf_cnpj": None,
        "nome": None,
        "email": None,
        "municipio": None,
        "uf": None,
    },
    "dados_comprador": {
        "tipo_pessoa": None,
        "cpf_cnpj": None,
        "nome": None,
        "email": None,
        "municipio": None,
        "uf": None,
        "endereco": None,
        "cep": None,
    },
    "dados_venda": {
        "valor_declarado_venda": None,
        "local_venda": None,
        "data_declarada_venda": None,
    },
}


NON_DIGIT_RE = re.compile(r"\D+")
DATE_RE = re.compile(r"\b\d{2}/\d{2}/\d{4}\b")
CPF_CNPJ_RE = re.compile(r"\d{3}\.?\d{3}\.?\d{3}-?\d{2}|\d{14}")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
MONEY_RE = re.compile(r"\d{1,3}(?:\.\d{3})*,\d{2}")
CHASSI_RE = re.compile(r"\b[A-HJ-NPR-Z0-9]{17}\b")
PDF_HYPHEN_VARIANTS = ("\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "\u2015", "\u2212")
TEXT_LAYER_MIN_CHARS = 80
TEXT_LAYER_ROW_HEIGHT = 24.0
TEXT_LAYER_MARGIN = 2.0
SUPPORTED_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")
MAX_OCR_IMAGE_SIDE = 3500


torch = None
AutoModelForImageTextToText = None
AutoProcessor = None


class DocumentoSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    numero_atpve: str | None = None
    numero_crv: str | None = None
    codigo_seguranca_crv: str | None = None
    data_emissao_crv: str | None = None


class DadosVeiculoSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    placa: str | None = None
    renavam: str | None = None
    chassi: str | None = None
    marca_modelo_versao: str | None = None
    cor_predominante: str | None = None
    categoria: str | None = None
    ano_fabricacao: str | None = None
    ano_modelo: str | None = None
    hodometro: str | None = None


class DadosPessoaSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tipo_pessoa: str | None = None
    cpf_cnpj: str | None = None
    nome: str | None = None
    email: str | None = None
    municipio: str | None = None
    uf: str | None = None


class DadosCompradorSchema(DadosPessoaSchema):
    model_config = ConfigDict(extra="forbid")

    endereco: str | None = None
    cep: str | None = None


class DadosVendaSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    valor_declarado_venda: float | None = None
    local_venda: str | None = None
    data_declarada_venda: str | None = None


class AtpveSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    success: Literal["TRUE", "FALSE"]
    documento: DocumentoSchema
    dados_veiculo: DadosVeiculoSchema
    dados_vendedor: DadosPessoaSchema
    dados_comprador: DadosCompradorSchema
    dados_venda: DadosVendaSchema


class AtpveExtractionError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        last_response: str | None = None,
        last_payload: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.last_response = last_response
        self.last_payload = last_payload


def configure_logging(verbose: bool) -> None:
    LOGGER.handlers.clear()
    LOGGER.propagate = False

    if not verbose:
        LOGGER.setLevel(logging.CRITICAL)
        return

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.DEBUG)


def ensure_ocr_dependencies_loaded() -> None:
    global torch
    global AutoModelForImageTextToText
    global AutoProcessor

    if torch is None:
        import torch as torch_module

        torch = torch_module

    if AutoModelForImageTextToText is None or AutoProcessor is None:
        from transformers import AutoModelForImageTextToText as auto_model
        from transformers import AutoProcessor as auto_processor
        from transformers.utils import logging as hf_logging

        warnings.filterwarnings("ignore", message="The image processor of type .*")
        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()
        AutoModelForImageTextToText = auto_model
        AutoProcessor = auto_processor


def log_compute_environment(requested_device: str) -> None:
    ensure_ocr_dependencies_loaded()
    cuda_available = torch.cuda.is_available()
    gpu_count = torch.cuda.device_count() if cuda_available else 0
    gpu_names = [torch.cuda.get_device_name(i) for i in range(gpu_count)] if cuda_available else []
    LOGGER.debug(
        "CUDA detectada=%s gpu_count=%s gpu_names=%s",
        "SIM" if cuda_available else "NAO",
        gpu_count,
        gpu_names,
    )

    effective_runtime, _, _ = select_runtime(requested_device)
    LOGGER.debug(
        "Dispositivo solicitado=%s dispositivo efetivo=%s",
        requested_device,
        effective_runtime.upper(),
    )


def build_empty_payload() -> dict[str, Any]:
    return copy.deepcopy(SCHEMA_TEMPLATE)


def coerce_to_string(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
    elif isinstance(value, bool):
        text = "true" if value else "false"
    elif isinstance(value, (int, float)):
        text = str(value)
    else:
        return None

    lowered = text.lower()
    if not text or lowered in {"null", "none", "n/a", "na", "undefined", "nao informado"}:
        return None
    return text


def digits_only(value: Any) -> str | None:
    text = coerce_to_string(value)
    if text is None:
        return None
    digits = NON_DIGIT_RE.sub("", text)
    return digits or None


def normalize_plate(value: Any) -> str | None:
    text = coerce_to_string(value)
    if text is None:
        return None
    normalized = re.sub(r"\s+", "", text).upper()
    return normalized or None


def normalize_chassi(value: Any) -> str | None:
    text = coerce_to_string(value)
    if text is None:
        return None
    normalized = re.sub(r"\s+", "", text).upper()
    return normalized or None


def normalize_email(value: Any) -> str | None:
    text = coerce_to_string(value)
    if text is None:
        return None
    return re.sub(r"\s+", "", text).upper()


def collapse_spaces(value: Any) -> str | None:
    text = coerce_to_string(value)
    if text is None:
        return None
    collapsed = re.sub(r"\s+", " ", text).strip()
    return collapsed or None


def collapse_spaces_upper(value: Any) -> str | None:
    text = collapse_spaces(value)
    if text is None:
        return None
    return text.upper()


def infer_tipo_pessoa(cpf_cnpj: str | None) -> str | None:
    if cpf_cnpj is None:
        return None
    if len(cpf_cnpj) == 11:
        return "PF"
    if len(cpf_cnpj) == 14:
        return "PJ"
    return None


def parse_json_money(value: Any) -> float | None:
    text = coerce_to_string(value)
    if text is None:
        return None

    normalized = re.sub(r"[^0-9,.\-]", "", text)
    if not normalized:
        return None

    if "," in normalized and "." in normalized:
        normalized = normalized.replace(".", "").replace(",", ".")
    elif "," in normalized:
        normalized = normalized.replace(",", ".")

    try:
        return round(float(normalized), 2)
    except ValueError:
        return None


def deep_merge_with_schema(template: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for key, default_value in template.items():
        candidate_value = candidate.get(key, default_value)
        if isinstance(default_value, dict):
            nested_candidate = candidate_value if isinstance(candidate_value, dict) else {}
            merged[key] = deep_merge_with_schema(default_value, nested_candidate)
        else:
            merged[key] = coerce_to_string(candidate_value)
    return merged


def normalize_payload(payload: dict[str, Any]) -> dict[str, Any]:
    normalized = deep_merge_with_schema(build_empty_payload(), payload)

    normalized["documento"]["numero_atpve"] = digits_only(normalized["documento"]["numero_atpve"])
    normalized["documento"]["numero_crv"] = digits_only(normalized["documento"]["numero_crv"])
    normalized["documento"]["codigo_seguranca_crv"] = digits_only(
        normalized["documento"]["codigo_seguranca_crv"]
    )
    normalized["documento"]["data_emissao_crv"] = collapse_spaces_upper(
        normalized["documento"]["data_emissao_crv"]
    )

    normalized["dados_veiculo"]["placa"] = normalize_plate(normalized["dados_veiculo"]["placa"])
    normalized["dados_veiculo"]["renavam"] = digits_only(normalized["dados_veiculo"]["renavam"])
    normalized["dados_veiculo"]["chassi"] = normalize_chassi(
        normalized["dados_veiculo"]["chassi"]
    )

    for key in (
        "marca_modelo_versao",
        "cor_predominante",
        "categoria",
        "ano_fabricacao",
        "ano_modelo",
        "hodometro",
    ):
        normalized["dados_veiculo"][key] = collapse_spaces_upper(normalized["dados_veiculo"][key])

    vendedor = normalized["dados_vendedor"]
    vendedor_cpf_cnpj = digits_only(vendedor.get("cpf_cnpj"))
    vendedor["cpf_cnpj"] = vendedor_cpf_cnpj
    vendedor["tipo_pessoa"] = infer_tipo_pessoa(vendedor_cpf_cnpj)
    vendedor["nome"] = collapse_spaces_upper(vendedor.get("nome"))
    vendedor["email"] = normalize_email(vendedor.get("email"))
    vendedor["municipio"] = collapse_spaces_upper(vendedor.get("municipio"))
    vendedor["uf"] = normalize_plate(vendedor.get("uf"))

    comprador = normalized["dados_comprador"]
    comprador_cpf_cnpj = digits_only(comprador.get("cpf_cnpj"))
    comprador["cpf_cnpj"] = comprador_cpf_cnpj
    comprador["tipo_pessoa"] = infer_tipo_pessoa(comprador_cpf_cnpj)
    comprador["nome"] = collapse_spaces_upper(comprador.get("nome"))
    comprador["email"] = normalize_email(comprador.get("email"))
    comprador["municipio"] = collapse_spaces_upper(comprador.get("municipio"))
    comprador["uf"] = normalize_plate(comprador.get("uf"))
    comprador["endereco"] = collapse_spaces_upper(comprador.get("endereco"))
    comprador["cep"] = digits_only(comprador.get("cep"))

    normalized["dados_venda"]["valor_declarado_venda"] = parse_json_money(
        normalized["dados_venda"]["valor_declarado_venda"]
    )
    normalized["dados_venda"]["local_venda"] = collapse_spaces_upper(
        normalized["dados_venda"]["local_venda"]
    )
    normalized["dados_venda"]["data_declarada_venda"] = collapse_spaces_upper(
        normalized["dados_venda"]["data_declarada_venda"]
    )

    normalized["success"] = "TRUE" if has_relevant_data(normalized) else "FALSE"
    return normalized


def has_relevant_data(payload: dict[str, Any]) -> bool:
    for group in RELEVANT_FIELD_GROUPS:
        section = payload.get(group, {})
        if not isinstance(section, dict):
            continue
        if any(value is not None for value in section.values()):
            return True
    return False


def validate_payload(payload: dict[str, Any]) -> dict[str, Any]:
    validated = AtpveSchema.model_validate(payload)
    return validated.model_dump()


def resolve_primary_device(model: AutoModelForImageTextToText) -> torch.device:
    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, dict):
        for mapped_device in device_map.values():
            if mapped_device == "disk":
                continue
            if isinstance(mapped_device, int):
                return torch.device(f"cuda:{mapped_device}")
            if isinstance(mapped_device, str):
                return torch.device(mapped_device)

    for parameter in model.parameters():
        if parameter.device.type != "meta":
            return parameter.device

    return torch.device("cpu")


def select_runtime(device: str) -> tuple[str, torch.dtype, str | None]:
    ensure_ocr_dependencies_loaded()
    normalized_device = device.lower()
    if normalized_device not in {"auto", "cpu", "cuda"}:
        raise ValueError("--device deve ser um de: auto, cpu, cuda")

    if normalized_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA foi solicitado, mas nao esta disponivel.")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return "cuda", dtype, "auto"

    if normalized_device == "cpu":
        return "cpu", torch.float32, None

    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return "cuda", dtype, "auto"

    return "cpu", torch.float32, None


@lru_cache(maxsize=2)
def load_local_model(model_path: str, device: str) -> tuple[Any, Any]:
    ensure_ocr_dependencies_loaded()
    runtime_device, torch_dtype, device_map = select_runtime(device)
    LOGGER.debug(
        "Carregando modelo local. model_path=%s runtime_device=%s torch_dtype=%s device_map=%s",
        model_path,
        runtime_device,
        torch_dtype,
        device_map,
    )
    processor = AutoProcessor.from_pretrained(model_path, use_fast=False)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        device_map=device_map,
        low_cpu_mem_usage=True,
    )
    model.eval()

    if runtime_device == "cpu":
        model.to("cpu")

    LOGGER.debug("Modelo e processor carregados com sucesso.")
    return processor, model


def is_pdf_file(file_path: Path) -> bool:
    return file_path.suffix.lower() == ".pdf"


def resize_image_if_needed(
    image: Image.Image,
    *,
    max_width_or_height: int,
) -> Image.Image:
    width, height = image.size
    longest_side = max(width, height)
    if longest_side <= max_width_or_height:
        return image

    scale = max_width_or_height / longest_side
    resized = image.resize(
        (
            max(1, int(round(width * scale))),
            max(1, int(round(height * scale))),
        ),
        Image.Resampling.LANCZOS,
    )
    LOGGER.debug(
        "Imagem redimensionada. original_size=%sx%s resized_size=%sx%s scale=%.4f",
        width,
        height,
        resized.size[0],
        resized.size[1],
        scale,
    )
    return resized


def render_pdf_to_images(
    pdf_path: Path,
    *,
    dpi: int = 200,
    max_width_or_height: int = MAX_OCR_IMAGE_SIDE,
) -> list[Image.Image]:
    LOGGER.debug(
        "Renderizando PDF em imagens. pdf_path=%s dpi=%s max_width_or_height=%s",
        pdf_path,
        dpi,
        max_width_or_height,
    )
    if not pdf_path.exists():
        raise FileNotFoundError(f"Arquivo nao encontrado: {pdf_path}")
    if not is_pdf_file(pdf_path):
        raise ValueError(f"O arquivo precisa ser PDF: {pdf_path}")

    document = pdfium.PdfDocument(str(pdf_path))
    images: list[Image.Image] = []

    try:
        total_pages = len(document)
        LOGGER.debug("PDF aberto com %s pagina(s).", total_pages)
        if total_pages == 0:
            raise ValueError("O PDF nao possui paginas.")

        for page_index in range(total_pages):
            page = document[page_index]
            width, height = page.get_size()
            scale = dpi / 72.0
            longest_side = max(width, height)
            if longest_side * scale > max_width_or_height:
                scale = max_width_or_height / longest_side
            LOGGER.debug(
                "Renderizando pagina %s/%s. width=%s height=%s scale=%.4f",
                page_index + 1,
                total_pages,
                width,
                height,
                scale,
            )

            bitmap = page.render(scale=scale)
            try:
                image = bitmap.to_pil()
                if image.mode != "RGB":
                    image = image.convert("RGB")
                images.append(image)
                LOGGER.debug(
                    "Pagina %s renderizada. image_size=%sx%s",
                    page_index + 1,
                    image.size[0],
                    image.size[1],
                )
            finally:
                bitmap.close()
                page.close()
    finally:
        document.close()

    if not images:
        raise ValueError("Nenhuma pagina foi renderizada do PDF.")

    LOGGER.debug("Renderizacao concluida com %s imagem(ns).", len(images))
    return images


def load_image_to_ocr_input(
    image_path: Path,
    *,
    max_width_or_height: int = MAX_OCR_IMAGE_SIDE,
) -> list[Image.Image]:
    LOGGER.debug(
        "Carregando imagem de entrada. image_path=%s max_width_or_height=%s",
        image_path,
        max_width_or_height,
    )
    if not image_path.exists():
        raise FileNotFoundError(f"Arquivo nao encontrado: {image_path}")

    try:
        with Image.open(image_path) as image:
            rgb_image = ImageOps.exif_transpose(image).convert("RGB")
    except UnidentifiedImageError as exc:
        supported = ", ".join(SUPPORTED_IMAGE_EXTENSIONS)
        raise ValueError(
            f"O arquivo precisa ser PDF ou imagem suportada ({supported}): {image_path}"
        ) from exc
    except OSError as exc:
        raise ValueError(f"Nao foi possivel abrir a imagem de entrada: {image_path}") from exc

    rgb_image = resize_image_if_needed(
        rgb_image,
        max_width_or_height=max_width_or_height,
    )
    LOGGER.debug(
        "Imagem carregada para OCR. image_size=%sx%s",
        rgb_image.size[0],
        rgb_image.size[1],
    )
    return [rgb_image]


def load_atpve_input_to_images(
    atpve_path: Path,
    *,
    dpi: int = 200,
    max_width_or_height: int = MAX_OCR_IMAGE_SIDE,
) -> list[Image.Image]:
    if is_pdf_file(atpve_path):
        return render_pdf_to_images(
            atpve_path,
            dpi=dpi,
            max_width_or_height=max_width_or_height,
        )
    return load_image_to_ocr_input(
        atpve_path,
        max_width_or_height=max_width_or_height,
    )


def normalize_pdf_text_layer_text(value: str | None) -> str | None:
    text = coerce_to_string(value)
    if text is None:
        return None

    for source in PDF_HYPHEN_VARIANTS:
        text = text.replace(source, "-")

    text = text.replace("\r", "\n").replace("\ufffd", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return text.strip() or None


def list_nonempty_pdf_lines(value: str | None) -> list[str]:
    text = normalize_pdf_text_layer_text(value)
    if text is None:
        return []
    return [line.strip() for line in text.splitlines() if line.strip()]


def flatten_pdf_inline_text(value: str | None) -> str | None:
    text = normalize_pdf_text_layer_text(value)
    if text is None:
        return None
    flattened = text.replace("\n", "")
    flattened = re.sub(r"\s+", " ", flattened).strip()
    return flattened or None


def find_pdf_text_bounds(
    text_page: Any,
    terms: str | tuple[str, ...],
    *,
    occurrence: int = 1,
) -> tuple[float, float, float, float] | None:
    search_terms = (terms,) if isinstance(terms, str) else terms

    for term in search_terms:
        searcher = text_page.search(term)
        found_count = 0
        try:
            while True:
                match = searcher.get_next()
                if not match:
                    break

                found_count += 1
                if found_count != occurrence:
                    continue

                start_index, char_count = match
                rect_count = text_page.count_rects(start_index, char_count)
                if rect_count <= 0:
                    return None

                rects = [text_page.get_rect(index) for index in range(rect_count)]
                return (
                    min(rect[0] for rect in rects),
                    min(rect[1] for rect in rects),
                    max(rect[2] for rect in rects),
                    max(rect[3] for rect in rects),
                )
        finally:
            searcher.close()

    return None


def extract_pdf_text_region(
    text_page: Any,
    *,
    left: float,
    bottom: float,
    right: float,
    top: float,
) -> str | None:
    if left >= right or bottom >= top:
        return None

    text = text_page.get_text_bounded(left=left, bottom=bottom, right=right, top=top)
    return normalize_pdf_text_layer_text(text)


def extract_text_between_rows(
    text_page: Any,
    *,
    label_bounds: tuple[float, float, float, float],
    lower_top: float,
    left: float,
    right: float,
) -> str | None:
    return extract_pdf_text_region(
        text_page,
        left=left,
        bottom=lower_top + TEXT_LAYER_MARGIN,
        right=right,
        top=label_bounds[1] - TEXT_LAYER_MARGIN,
    )


def extract_text_below_label(
    text_page: Any,
    *,
    label_bounds: tuple[float, float, float, float],
    left: float,
    right: float,
    height: float = TEXT_LAYER_ROW_HEIGHT,
) -> str | None:
    return extract_pdf_text_region(
        text_page,
        left=left,
        bottom=label_bounds[1] - height,
        right=right,
        top=label_bounds[1] - TEXT_LAYER_MARGIN,
    )


def extract_cpf_cnpj_and_email(value: str | None) -> tuple[str | None, str | None]:
    text = flatten_pdf_inline_text(value)
    if text is None:
        return None, None

    cpf_cnpj_match = CPF_CNPJ_RE.search(text)
    email_match = EMAIL_RE.search(text)
    return (
        cpf_cnpj_match.group(0) if cpf_cnpj_match else None,
        email_match.group(0) if email_match else None,
    )


def extract_chassi_from_text_layer(value: str | None) -> str | None:
    text = collapse_spaces_upper(normalize_pdf_text_layer_text(value))
    if text is None:
        return None

    match = CHASSI_RE.search(text)
    if match:
        return match.group(0)
    return text


def extract_local_venda_from_block(value: str | None) -> str | None:
    ignored_labels = {
        normalize_label("VALOR DECLARADO NA VENDA: R$"),
        normalize_label("LOCAL"),
        normalize_label("DATA DECLARADA DA VENDA"),
    }

    for line in reversed(list_nonempty_pdf_lines(value)):
        normalized_line = normalize_label(line)
        if normalized_line in ignored_labels:
            continue
        if DATE_RE.search(line) or MONEY_RE.search(line):
            continue
        if normalized_line.startswith("AUTORIZO ") or normalized_line.startswith("O REGISTRO "):
            continue
        return collapse_spaces(line)

    return None


def parse_atpve_from_text_layer_page(
    page: Any,
    text_page: Any,
    *,
    page_index: int,
) -> dict[str, Any] | None:
    page_width = page.get_bbox()[2]

    label_bounds = {
        "renavam": find_pdf_text_bounds(text_page, "CÓDIGO RENAVAM"),
        "placa": find_pdf_text_bounds(text_page, "PLACA"),
        "ano_fabricacao": find_pdf_text_bounds(text_page, "ANO FABRICAÇÃO"),
        "ano_modelo": find_pdf_text_bounds(text_page, "ANO MODELO"),
        "marca_modelo_versao": find_pdf_text_bounds(text_page, "MARCA / MODELO / VERSÃO"),
        "categoria": find_pdf_text_bounds(text_page, "CAT"),
        "cor_predominante": find_pdf_text_bounds(text_page, "COR PREDOMINANTE"),
        "chassi": find_pdf_text_bounds(text_page, "CHASSI"),
        "numero_crv": find_pdf_text_bounds(text_page, "NÚMERO CRV"),
        "codigo_seguranca_crv": find_pdf_text_bounds(text_page, "CÓDIGO DE SEGURANÇA CRV"),
        "numero_atpve": find_pdf_text_bounds(text_page, "NÚMERO ATPVe"),
        "data_emissao_crv": find_pdf_text_bounds(text_page, "DATA EMISSÃO DO CRV"),
        "hodometro": find_pdf_text_bounds(text_page, "HODÔMETRO"),
        "seller_name": find_pdf_text_bounds(text_page, "NOME", occurrence=1),
        "seller_cpf_cnpj": find_pdf_text_bounds(text_page, "CPF/CNPJ", occurrence=1),
        "seller_email": find_pdf_text_bounds(text_page, ("E‐MAIL", "E-MAIL"), occurrence=1),
        "seller_municipio": find_pdf_text_bounds(
            text_page,
            "MUNICÍPIO DE DOMICÍLIO OU RESIDÊNCIA",
            occurrence=1,
        ),
        "buyer_header": find_pdf_text_bounds(text_page, "IDENTIFICAÇÃO DO COMPRADOR"),
        "buyer_name": find_pdf_text_bounds(text_page, "NOME", occurrence=2),
        "buyer_cpf_cnpj": find_pdf_text_bounds(text_page, "CPF/CNPJ", occurrence=2),
        "buyer_email": find_pdf_text_bounds(text_page, ("E‐MAIL", "E-MAIL"), occurrence=2),
        "buyer_municipio": find_pdf_text_bounds(
            text_page,
            "MUNICÍPIO DE DOMICÍLIO OU RESIDÊNCIA",
            occurrence=2,
        ),
        "buyer_endereco": find_pdf_text_bounds(text_page, "ENDEREÇO DE DOMICÍLIO OU RESIDÊNCIA"),
        "buyer_assinatura": find_pdf_text_bounds(text_page, "ASSINATURA DO COMPRADOR"),
        "valor_venda": find_pdf_text_bounds(text_page, "Valor declarado na venda: R$"),
        "local_venda": find_pdf_text_bounds(text_page, "LOCAL"),
        "data_venda": find_pdf_text_bounds(text_page, "DATA DECLARADA DA VENDA"),
    }
    missing_labels = [name for name, bounds in label_bounds.items() if bounds is None]
    if missing_labels:
        LOGGER.debug(
            "Pagina %s nao possui todos os rotulos esperados na camada de texto. missing=%s",
            page_index,
            missing_labels,
        )
        return None

    seller_identity_top = min(
        label_bounds["seller_cpf_cnpj"][1],
        label_bounds["seller_email"][1],
    )
    buyer_identity_top = min(
        label_bounds["buyer_cpf_cnpj"][1],
        label_bounds["buyer_email"][1],
    )

    payload = build_empty_payload()

    payload["documento"]["numero_atpve"] = digits_only(
        extract_text_between_rows(
            text_page,
            label_bounds=label_bounds["numero_atpve"],
            lower_top=label_bounds["hodometro"][3],
            left=label_bounds["numero_atpve"][0] - TEXT_LAYER_MARGIN,
            right=label_bounds["data_emissao_crv"][0] - TEXT_LAYER_MARGIN,
        )
    )
    payload["documento"]["numero_crv"] = digits_only(
        extract_text_between_rows(
            text_page,
            label_bounds=label_bounds["numero_crv"],
            lower_top=label_bounds["numero_atpve"][3],
            left=label_bounds["numero_crv"][0] - TEXT_LAYER_MARGIN,
            right=label_bounds["codigo_seguranca_crv"][0] - TEXT_LAYER_MARGIN,
        )
    )
    payload["documento"]["codigo_seguranca_crv"] = digits_only(
        extract_text_between_rows(
            text_page,
            label_bounds=label_bounds["codigo_seguranca_crv"],
            lower_top=label_bounds["data_emissao_crv"][3],
            left=label_bounds["codigo_seguranca_crv"][0] - TEXT_LAYER_MARGIN,
            right=page_width * 0.55,
        )
    )
    payload["documento"]["data_emissao_crv"] = (
        DATE_RE.search(
            extract_text_between_rows(
                text_page,
                label_bounds=label_bounds["data_emissao_crv"],
                lower_top=label_bounds["hodometro"][3],
                left=label_bounds["data_emissao_crv"][0] - TEXT_LAYER_MARGIN,
                right=page_width * 0.45,
            )
            or ""
        )
        or None
    )
    if payload["documento"]["data_emissao_crv"] is not None:
        payload["documento"]["data_emissao_crv"] = payload["documento"]["data_emissao_crv"].group(0)

    payload["dados_veiculo"]["placa"] = collapse_spaces(
        extract_text_between_rows(
            text_page,
            label_bounds=label_bounds["placa"],
            lower_top=max(label_bounds["ano_fabricacao"][3], label_bounds["ano_modelo"][3]),
            left=label_bounds["placa"][0] - TEXT_LAYER_MARGIN,
            right=label_bounds["ano_modelo"][2] + 20.0,
        )
    )
    payload["dados_veiculo"]["renavam"] = digits_only(
        extract_text_between_rows(
            text_page,
            label_bounds=label_bounds["renavam"],
            lower_top=label_bounds["placa"][3],
            left=label_bounds["renavam"][0] - TEXT_LAYER_MARGIN,
            right=label_bounds["ano_modelo"][2] + 20.0,
        )
    )
    payload["dados_veiculo"]["chassi"] = extract_chassi_from_text_layer(
        extract_text_between_rows(
            text_page,
            label_bounds=label_bounds["chassi"],
            lower_top=label_bounds["codigo_seguranca_crv"][3],
            left=label_bounds["chassi"][0] - TEXT_LAYER_MARGIN,
            right=page_width * 0.55,
        )
    )
    payload["dados_veiculo"]["marca_modelo_versao"] = collapse_spaces(
        extract_text_between_rows(
            text_page,
            label_bounds=label_bounds["marca_modelo_versao"],
            lower_top=label_bounds["categoria"][3],
            left=label_bounds["marca_modelo_versao"][0] - TEXT_LAYER_MARGIN,
            right=page_width * 0.45,
        )
    )
    payload["dados_veiculo"]["cor_predominante"] = collapse_spaces(
        extract_text_between_rows(
            text_page,
            label_bounds=label_bounds["cor_predominante"],
            lower_top=label_bounds["numero_crv"][3],
            left=label_bounds["cor_predominante"][0] - TEXT_LAYER_MARGIN,
            right=label_bounds["chassi"][0] - TEXT_LAYER_MARGIN,
        )
    )
    payload["dados_veiculo"]["categoria"] = collapse_spaces(
        extract_text_between_rows(
            text_page,
            label_bounds=label_bounds["categoria"],
            lower_top=label_bounds["cor_predominante"][3],
            left=label_bounds["categoria"][0] - TEXT_LAYER_MARGIN,
            right=page_width * 0.2,
        )
    )
    payload["dados_veiculo"]["ano_fabricacao"] = digits_only(
        extract_text_between_rows(
            text_page,
            label_bounds=label_bounds["ano_fabricacao"],
            lower_top=label_bounds["marca_modelo_versao"][3],
            left=label_bounds["ano_fabricacao"][0] - TEXT_LAYER_MARGIN,
            right=label_bounds["ano_modelo"][0] - TEXT_LAYER_MARGIN,
        )
    )
    payload["dados_veiculo"]["ano_modelo"] = digits_only(
        extract_text_between_rows(
            text_page,
            label_bounds=label_bounds["ano_modelo"],
            lower_top=label_bounds["marca_modelo_versao"][3],
            left=label_bounds["ano_modelo"][0] - TEXT_LAYER_MARGIN,
            right=page_width * 0.33,
        )
    )
    payload["dados_veiculo"]["hodometro"] = digits_only(
        extract_text_between_rows(
            text_page,
            label_bounds=label_bounds["hodometro"],
            lower_top=label_bounds["buyer_header"][3],
            left=label_bounds["hodometro"][0] - TEXT_LAYER_MARGIN,
            right=page_width * 0.2,
        )
    )

    seller_name = collapse_spaces(
        extract_text_between_rows(
            text_page,
            label_bounds=label_bounds["seller_name"],
            lower_top=max(label_bounds["seller_cpf_cnpj"][3], label_bounds["seller_email"][3]),
            left=label_bounds["seller_name"][0] - TEXT_LAYER_MARGIN,
            right=page_width,
        )
    )
    seller_cpf_cnpj, seller_email = extract_cpf_cnpj_and_email(
        extract_pdf_text_region(
            text_page,
            left=label_bounds["seller_cpf_cnpj"][0] - TEXT_LAYER_MARGIN,
            bottom=label_bounds["seller_municipio"][3] + TEXT_LAYER_MARGIN,
            right=page_width,
            top=seller_identity_top - TEXT_LAYER_MARGIN,
        )
    )
    seller_municipio, seller_uf = split_municipio_uf(
        extract_text_below_label(
            text_page,
            label_bounds=label_bounds["seller_municipio"],
            left=label_bounds["seller_municipio"][0] - TEXT_LAYER_MARGIN,
            right=page_width,
        ),
        None,
    )
    payload["dados_vendedor"] = {
        "tipo_pessoa": None,
        "cpf_cnpj": seller_cpf_cnpj,
        "nome": seller_name,
        "email": seller_email,
        "municipio": seller_municipio,
        "uf": seller_uf,
    }

    buyer_name = collapse_spaces(
        extract_text_between_rows(
            text_page,
            label_bounds=label_bounds["buyer_name"],
            lower_top=max(label_bounds["buyer_cpf_cnpj"][3], label_bounds["buyer_email"][3]),
            left=label_bounds["buyer_name"][0] - TEXT_LAYER_MARGIN,
            right=page_width,
        )
    )
    buyer_cpf_cnpj, buyer_email = extract_cpf_cnpj_and_email(
        extract_pdf_text_region(
            text_page,
            left=label_bounds["buyer_cpf_cnpj"][0] - TEXT_LAYER_MARGIN,
            bottom=label_bounds["buyer_municipio"][3] + TEXT_LAYER_MARGIN,
            right=page_width,
            top=buyer_identity_top - TEXT_LAYER_MARGIN,
        )
    )
    buyer_municipio, buyer_uf = split_municipio_uf(
        extract_text_below_label(
            text_page,
            label_bounds=label_bounds["buyer_municipio"],
            left=label_bounds["buyer_municipio"][0] - TEXT_LAYER_MARGIN,
            right=page_width,
        ),
        None,
    )
    buyer_endereco, buyer_cep = split_address_and_cep(
        collapse_spaces(
            extract_pdf_text_region(
                text_page,
                left=label_bounds["buyer_endereco"][0] - TEXT_LAYER_MARGIN,
                bottom=label_bounds["buyer_assinatura"][3] + TEXT_LAYER_MARGIN,
                right=page_width,
                top=label_bounds["buyer_endereco"][1] - TEXT_LAYER_MARGIN,
            )
        )
    )
    payload["dados_comprador"] = {
        "tipo_pessoa": None,
        "cpf_cnpj": buyer_cpf_cnpj,
        "nome": buyer_name,
        "email": buyer_email,
        "municipio": buyer_municipio,
        "uf": buyer_uf,
        "endereco": buyer_endereco,
        "cep": buyer_cep,
    }

    sale_block = extract_pdf_text_region(
        text_page,
        left=label_bounds["valor_venda"][0] - TEXT_LAYER_MARGIN,
        bottom=label_bounds["data_venda"][1] - 28.0,
        right=page_width,
        top=label_bounds["valor_venda"][3] + TEXT_LAYER_MARGIN,
    )
    sale_value_match = MONEY_RE.search(sale_block or "")
    sale_date_matches = DATE_RE.findall(sale_block or "")
    payload["dados_venda"] = {
        "valor_declarado_venda": sale_value_match.group(0) if sale_value_match else None,
        "local_venda": extract_local_venda_from_block(sale_block),
        "data_declarada_venda": sale_date_matches[-1] if sale_date_matches else None,
    }

    LOGGER.debug(
        "Payload extraido da camada de texto da pagina %s antes da normalizacao:\n%s",
        page_index,
        json.dumps(payload, ensure_ascii=False, indent=2),
    )
    return payload


def try_extract_atpve_from_pdf_text_layer(pdf_path: Path) -> dict[str, Any] | None:
    LOGGER.debug("Tentando extracao rapida via camada de texto do PDF.")
    document = pdfium.PdfDocument(str(pdf_path))

    try:
        total_pages = len(document)
        LOGGER.debug("PDF aberto para camada de texto com %s pagina(s).", total_pages)

        for page_number in range(total_pages):
            page = document[page_number]
            text_page = page.get_textpage()

            try:
                char_count = text_page.count_chars()
                LOGGER.debug(
                    "Pagina %s possui %s caractere(s) disponiveis na camada de texto.",
                    page_number + 1,
                    char_count,
                )
                if char_count < TEXT_LAYER_MIN_CHARS:
                    continue

                payload = parse_atpve_from_text_layer_page(
                    page,
                    text_page,
                    page_index=page_number + 1,
                )
                if payload is None:
                    continue

                normalized_payload = normalize_payload(payload)
                LOGGER.debug(
                    "Payload da camada de texto normalizado:\n%s",
                    json.dumps(normalized_payload, ensure_ascii=False, indent=2),
                )
                validated_payload = validate_payload(normalized_payload)
                LOGGER.debug(
                    "Payload da camada de texto validado:\n%s",
                    json.dumps(validated_payload, ensure_ascii=False, indent=2),
                )

                if validated_payload["success"] == "TRUE":
                    LOGGER.debug(
                        "Extracao via camada de texto concluida com sucesso na pagina %s.",
                        page_number + 1,
                    )
                    return validated_payload

                LOGGER.debug(
                    "Camada de texto da pagina %s nao trouxe dados relevantes suficientes.",
                    page_number + 1,
                )
            except (ValidationError, ValueError, RuntimeError) as exc:
                LOGGER.debug(
                    "Falha ao extrair pela camada de texto na pagina %s: %s",
                    page_number + 1,
                    exc,
                )
            finally:
                text_page.close()
                page.close()
    finally:
        document.close()

    LOGGER.debug("Camada de texto indisponivel ou insuficiente; seguindo para OCR.")
    return None


def build_prompt_for_attempt(attempt: int, previous_error: str | None) -> str:
    if attempt == 1 or previous_error is None:
        return OCR_PROMPT

    retry_suffix = f"""
Leia novamente o documento inteiro e preserve todos os campos legiveis.
Falha anterior: {previous_error}
""".strip()
    return f"{OCR_PROMPT}\n{retry_suffix}"


def generate_model_response(
    *,
    images: list[Image.Image],
    prompt: str,
    model_path: Path,
    device: str,
    max_new_tokens: int,
) -> str:
    cache_before = load_local_model.cache_info()
    processor, model = load_local_model(str(model_path), device)
    cache_after = load_local_model.cache_info()
    if cache_after.misses > cache_before.misses:
        LOGGER.debug("Modelo carregado do disco para esta execucao.")
    else:
        LOGGER.debug("Modelo recuperado do cache em memoria.")
    primary_device = resolve_primary_device(model)
    LOGGER.debug(
        "Iniciando OCR. total_paginas=%s primary_device=%s max_new_tokens=%s",
        len(images),
        primary_device,
        max_new_tokens,
    )
    page_texts: list[str] = []

    for page_index, image in enumerate(images, start=1):
        LOGGER.debug(
            "Processando OCR da pagina %s/%s. image_size=%sx%s",
            page_index,
            len(images),
            image.size[0],
            image.size[1],
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )

        for key, value in list(inputs.items()):
            if hasattr(value, "to"):
                inputs[key] = value.to(primary_device)

        inputs.pop("token_type_ids", None)

        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        prompt_tokens = inputs["input_ids"].shape[1]
        output_ids = generated_ids[0][prompt_tokens:]
        page_text = processor.decode(
            output_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).strip()
        if page_text:
            page_texts.append(page_text)
            LOGGER.debug("OCR bruto da pagina %s:\n%s", page_index, page_text)
        else:
            LOGGER.debug("OCR da pagina %s retornou vazio.", page_index)

    combined_text = "\n\n".join(page_texts).strip()
    LOGGER.debug("OCR combinado final:\n%s", combined_text)
    return combined_text


def normalize_label(value: str) -> str:
    stripped = unicodedata.normalize("NFKD", value)
    ascii_only = stripped.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", ascii_only).strip().upper()


def build_line_views(text: str) -> tuple[list[str], list[str]]:
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    normalized_lines = [normalize_label(line) for line in lines]
    return lines, normalized_lines


def find_label_index(
    normalized_lines: list[str],
    label: str,
    *,
    start: int = 0,
    end: int | None = None,
) -> int | None:
    end = len(normalized_lines) if end is None else end
    normalized_label = normalize_label(label)
    for index in range(start, end):
        if normalized_lines[index] == normalized_label:
            return index
    return None


def find_next_value(
    lines: list[str],
    normalized_lines: list[str],
    label: str,
    *,
    start: int = 0,
    end: int | None = None,
) -> str | None:
    label_index = find_label_index(normalized_lines, label, start=start, end=end)
    if label_index is None:
        return None

    end = len(lines) if end is None else end
    next_index = label_index + 1
    if next_index >= end:
        return None
    return lines[next_index]


def extract_block_after_label(
    lines: list[str],
    normalized_lines: list[str],
    label: str,
    *,
    start: int = 0,
    end: int | None = None,
    stop_labels: set[str] | None = None,
) -> str | None:
    label_index = find_label_index(normalized_lines, label, start=start, end=end)
    if label_index is None:
        return None

    end = len(lines) if end is None else end
    stop_labels = stop_labels or set()
    collected: list[str] = []

    for index in range(label_index + 1, end):
        if normalized_lines[index] in stop_labels:
            break
        collected.append(lines[index])

    if not collected:
        return None
    return collapse_spaces(" ".join(collected))


def find_line_starting_with(
    lines: list[str],
    normalized_lines: list[str],
    prefix: str,
    *,
    start: int = 0,
    end: int | None = None,
) -> str | None:
    end = len(lines) if end is None else end
    normalized_prefix = normalize_label(prefix)
    for index in range(start, end):
        if normalized_lines[index].startswith(normalized_prefix):
            return lines[index]
    return None


def split_address_and_cep(value: str | None) -> tuple[str | None, str | None]:
    if value is None:
        return None, None

    cep_match = re.search(r"\bCEP[:\s]*([0-9.\-]+)\b", value, flags=re.IGNORECASE)
    cep = cep_match.group(1) if cep_match else None
    endereco = value
    if cep_match:
        endereco = (value[: cep_match.start()] + value[cep_match.end() :]).strip(" ,;-")
    return collapse_spaces(endereco), collapse_spaces(cep)


def split_municipio_uf(municipio: str | None, uf: str | None) -> tuple[str | None, str | None]:
    municipio = collapse_spaces(municipio)
    uf = collapse_spaces(uf)

    if municipio and uf is None:
        match = re.match(r"^(.*?)[,\-/ ]+([A-Za-z]{2})$", municipio)
        if match:
            municipio = collapse_spaces(match.group(1))
            uf = match.group(2)

    return municipio, normalize_plate(uf)


def extract_person_data(
    lines: list[str],
    normalized_lines: list[str],
    *,
    start: int,
    end: int,
) -> dict[str, Any]:
    stop_labels = {
        normalize_label("NOME"),
        normalize_label("CPF/CNPJ"),
        normalize_label("E-MAIL"),
        normalize_label("MUNICIPIO DE DOMICILIO OU RESIDENCIA"),
        normalize_label("UF"),
        normalize_label("ENDERECO DE DOMICILIO OU RESIDENCIA"),
        normalize_label("ASSINATURA DO PROPRIETARIO (VENDEDOR)"),
        normalize_label("ASSINATURA DO COMPRADOR"),
        normalize_label("IDENTIFICACAO DO COMPRADOR"),
        normalize_label("MENSAGENS SENATRAN"),
    }

    municipio = find_next_value(
        lines,
        normalized_lines,
        "MUNICIPIO DE DOMICILIO OU RESIDENCIA",
        start=start,
        end=end,
    )
    uf = find_next_value(lines, normalized_lines, "UF", start=start, end=end)
    municipio, uf = split_municipio_uf(municipio, uf)

    endereco_raw = extract_block_after_label(
        lines,
        normalized_lines,
        "ENDERECO DE DOMICILIO OU RESIDENCIA",
        start=start,
        end=end,
        stop_labels=stop_labels,
    )
    endereco, cep = split_address_and_cep(endereco_raw)
    email_raw = extract_block_after_label(
        lines,
        normalized_lines,
        "E-MAIL",
        start=start,
        end=end,
        stop_labels=stop_labels,
    )

    return {
        "tipo_pessoa": None,
        "cpf_cnpj": find_next_value(lines, normalized_lines, "CPF/CNPJ", start=start, end=end),
        "nome": find_next_value(lines, normalized_lines, "NOME", start=start, end=end),
        "email": email_raw,
        "municipio": municipio,
        "uf": uf,
        "endereco": endereco,
        "cep": cep,
    }


def parse_atpve_from_ocr_text(text: str) -> dict[str, Any]:
    lines, normalized_lines = build_line_views(text)
    LOGGER.debug("Texto OCR possui %s linha(s) uteis.", len(lines))
    payload = build_empty_payload()

    payload["documento"]["numero_atpve"] = find_next_value(lines, normalized_lines, "NUMERO ATPVE")
    payload["documento"]["numero_crv"] = find_next_value(lines, normalized_lines, "NUMERO CRV")
    payload["documento"]["codigo_seguranca_crv"] = find_next_value(
        lines,
        normalized_lines,
        "CODIGO DE SEGURANCA CRV",
    )
    payload["documento"]["data_emissao_crv"] = find_next_value(
        lines,
        normalized_lines,
        "DATA EMISSAO DO CRV",
    )

    payload["dados_veiculo"]["placa"] = find_next_value(lines, normalized_lines, "PLACA")
    payload["dados_veiculo"]["renavam"] = find_next_value(lines, normalized_lines, "CODIGO RENAVAM")
    payload["dados_veiculo"]["chassi"] = find_next_value(lines, normalized_lines, "CHASSI")
    payload["dados_veiculo"]["marca_modelo_versao"] = find_next_value(
        lines,
        normalized_lines,
        "MARCA / MODELO / VERSAO",
    )
    payload["dados_veiculo"]["cor_predominante"] = find_next_value(
        lines,
        normalized_lines,
        "COR PREDOMINANTE",
    )
    payload["dados_veiculo"]["categoria"] = find_next_value(lines, normalized_lines, "CAT")
    payload["dados_veiculo"]["ano_fabricacao"] = find_next_value(
        lines,
        normalized_lines,
        "ANO FABRICACAO",
    )
    payload["dados_veiculo"]["ano_modelo"] = find_next_value(lines, normalized_lines, "ANO MODELO")
    payload["dados_veiculo"]["hodometro"] = find_next_value(lines, normalized_lines, "HODOMETRO")

    vendedor_start = find_label_index(normalized_lines, "IDENTIFICACAO DO VENDEDOR")
    comprador_start = find_label_index(normalized_lines, "IDENTIFICACAO DO COMPRADOR")
    mensagens_start = find_label_index(normalized_lines, "MENSAGENS SENATRAN")

    if vendedor_start is not None:
        vendedor_end = comprador_start if comprador_start is not None else len(lines)
        payload["dados_vendedor"] = extract_person_data(
            lines,
            normalized_lines,
            start=vendedor_start,
            end=vendedor_end,
        )

    if comprador_start is not None:
        comprador_end = mensagens_start if mensagens_start is not None else len(lines)
        payload["dados_comprador"] = extract_person_data(
            lines,
            normalized_lines,
            start=comprador_start,
            end=comprador_end,
        )

    valor_linha = find_line_starting_with(
        lines,
        normalized_lines,
        "VALOR DECLARADO NA VENDA:",
    )
    if valor_linha:
        payload["dados_venda"]["valor_declarado_venda"] = collapse_spaces(
            valor_linha.split(":", 1)[-1]
        )

    local_linha = find_line_starting_with(lines, normalized_lines, "LOCAL ")
    if local_linha:
        payload["dados_venda"]["local_venda"] = collapse_spaces(local_linha[5:])

    data_venda_linha = find_line_starting_with(
        lines,
        normalized_lines,
        "DATA DECLARADA DA VENDA",
    )
    if data_venda_linha:
        payload["dados_venda"]["data_declarada_venda"] = collapse_spaces(
            re.sub(r"(?i)^DATA DECLARADA DA VENDA", "", data_venda_linha).strip()
        )

    LOGGER.debug(
        "Payload extraido do OCR antes da normalizacao:\n%s",
        json.dumps(payload, ensure_ascii=False, indent=2),
    )
    return payload


def extract_atpve(
    atpve_path: str | Path,
    *,
    model_path: str | Path | None = None,
    max_attempts: int = 3,
    dpi: int = 200,
    max_new_tokens: int = 2048,
    device: str = "auto",
    verbose: bool = False,
) -> dict[str, Any]:
    configure_logging(verbose)
    if max_attempts < 1:
        raise ValueError("max_attempts precisa ser maior ou igual a 1.")

    atpve_path = Path(atpve_path).expanduser().resolve()
    model_path = (
        Path(model_path).expanduser().resolve()
        if model_path
        else Path(__file__).resolve().parent
    )
    LOGGER.debug(
        "Iniciando extracao. atpve_path=%s model_path=%s max_attempts=%s dpi=%s max_new_tokens=%s device=%s",
        atpve_path,
        model_path,
        max_attempts,
        dpi,
        max_new_tokens,
        device,
    )
    if not atpve_path.exists():
        raise FileNotFoundError(f"Arquivo nao encontrado: {atpve_path}")

    if is_pdf_file(atpve_path):
        text_layer_payload = try_extract_atpve_from_pdf_text_layer(atpve_path)
        if text_layer_payload is not None:
            return text_layer_payload

    log_compute_environment(device)
    images = load_atpve_input_to_images(atpve_path, dpi=dpi)

    last_error: str | None = None
    last_response: str | None = None
    last_payload: dict[str, Any] | None = None

    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt_for_attempt(attempt, last_error)
        LOGGER.debug("Tentativa %s/%s com prompt: %s", attempt, max_attempts, prompt)
        raw_response: str | None = None
        validated_payload: dict[str, Any] | None = None
        try:
            raw_response = generate_model_response(
                images=images,
                prompt=prompt,
                model_path=model_path,
                device=device,
                max_new_tokens=max_new_tokens,
            )
            parsed_payload = parse_atpve_from_ocr_text(raw_response)
            normalized_payload = normalize_payload(parsed_payload)
            LOGGER.debug(
                "Payload normalizado:\n%s",
                json.dumps(normalized_payload, ensure_ascii=False, indent=2),
            )
            validated_payload = validate_payload(normalized_payload)
            LOGGER.debug(
                "Payload validado:\n%s",
                json.dumps(validated_payload, ensure_ascii=False, indent=2),
            )

            last_response = raw_response
            last_payload = validated_payload

            if validated_payload["success"] == "TRUE":
                LOGGER.debug("Extracao concluida com sucesso na tentativa %s.", attempt)
                return validated_payload

            last_error = "O modelo retornou JSON valido, mas sem dados relevantes confiaveis."
            LOGGER.debug(last_error)
        except (json.JSONDecodeError, ValidationError, ValueError, RuntimeError) as exc:
            last_error = str(exc)
            LOGGER.exception("Falha na tentativa %s: %s", attempt, exc)
            if raw_response is not None:
                last_response = raw_response
            if validated_payload is not None:
                last_payload = validated_payload
            continue

    LOGGER.error(
        "Extracao falhou apos %s tentativa(s). last_error=%s",
        max_attempts,
        last_error,
    )
    raise AtpveExtractionError(
        f"Nao foi possivel extrair um JSON valido com dados relevantes apos {max_attempts} tentativas.",
        last_response=last_response,
        last_payload=last_payload,
    )


def extract_atpve_from_pdf(
    pdf_path: str | Path,
    *,
    model_path: str | Path | None = None,
    max_attempts: int = 3,
    dpi: int = 200,
    max_new_tokens: int = 2048,
    device: str = "auto",
    verbose: bool = False,
) -> dict[str, Any]:
    return extract_atpve(
        pdf_path,
        model_path=model_path,
        max_attempts=max_attempts,
        dpi=dpi,
        max_new_tokens=max_new_tokens,
        device=device,
        verbose=verbose,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extrai dados de um arquivo ATPVe/CRV (PDF ou imagem) usando o modelo local GLM-OCR."
    )
    parser.add_argument(
        "--atpve",
        required=True,
        help=(
            r'Caminho do arquivo ATPVe/CRV (PDF ou imagem), por exemplo: '
            r'"C:\Users\daniel\Downloads\ATPVE.pdf" ou "C:\Users\daniel\Downloads\ATPVE.jpg"'
        ),
    )
    parser.add_argument(
        "--model-path",
        default=str(Path(__file__).resolve().parent),
        help="Diretorio com os arquivos do modelo local. Padrao: diretorio deste script.",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=3,
        help="Numero maximo de tentativas do modelo antes de lancar excecao. Padrao: 3.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="DPI usado para renderizar PDFs em imagem. Ignorado para imagens de entrada. Padrao: 200.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=2048,
        help="Numero maximo de tokens na resposta do modelo. Padrao: 2048.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Dispositivo para inferencia. Padrao: auto.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Mostra logs detalhados em stderr sem alterar o JSON de stdout, incluindo o tempo total ate o JSON final.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    start_time = perf_counter()
    json_generated = False

    try:
        result = extract_atpve(
            args.atpve,
            model_path=args.model_path,
            max_attempts=args.max_attempts,
            dpi=args.dpi,
            max_new_tokens=args.max_new_tokens,
            device=args.device,
            verbose=args.verbose,
        )
        json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
        sys.stdout.write("\n")
        sys.stdout.flush()
        json_generated = True
        return 0
    finally:
        if args.verbose:
            elapsed_seconds = perf_counter() - start_time
            if json_generated:
                LOGGER.debug(
                    "Tempo total ate concluir a tarefa e gerar o JSON final: %.2f segundos",
                    elapsed_seconds,
                )
            else:
                LOGGER.debug(
                    "Tempo total de execucao ate a falha antes do JSON final: %.2f segundos",
                    elapsed_seconds,
                )


if __name__ == "__main__":
    raise SystemExit(main())
