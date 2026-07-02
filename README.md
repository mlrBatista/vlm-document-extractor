# Document Data Extraction API

API orquestrada de **extração de dados de documentos** rodando **localmente**, em
**FastAPI + uvicorn**, gerenciada com **Poetry**. Implementa a arquitetura recomendada
no dossiê de pesquisa: um motor OCR compacto faz o volume, um VLM maior é acionado
seletivamente (para figuras e para regiões densas de campos), e *constrained decoding*
(GBNF) garante um JSON **válido por construção** — a saída é um JSON hierárquico livre
que espelha o próprio documento (sem schema fixo), atacando latência, custo e qualidade
ao mesmo tempo.

> **Stack 100% local.** O motor OCR ("menor" do gateway) e o VLM "maior" rodam **NATIVOS
> no Apple Silicon (Metal)**, cada um num servidor `mlx-vlm` apartado (portas 8111 e 8112);
> o mapper de texto roda **in-process via llama.cpp**. Não há serviço de inferência pago no
> caminho — só HTTP local para os dois servidores nativos.

---

## Quickstart (TL;DR)

Mac com Apple Silicon, Python 3.11+ e Poetry 2.x. Do zero ao primeiro `curl`:

```bash
# 1. Instalar (uma vez)
poetry run install            # deps base + dev + hooks de pre-commit
poetry run install-local      # extra `local`  → mapper de texto (llama.cpp / GBNF)
poetry run install-layout     # extra `layout` → detector de regiões (PP-DocLayoutV3)
poetry run setup-ocr          # cria o venv isolado .mlx-ocr-venv e instala o mlx-vlm
cp .env.example .env

# 2. Subir os serviços (3 terminais)
poetry run serve-ocr          # terminal 1 — motor OCR nativo   (Metal, :8111)
poetry run serve-vlm          # terminal 2 — VLM maior nativo   (Metal, :8112)
poetry run dev                # terminal 3 — API FastAPI         (:8000, auto-reload)

# 3. Testar
curl -s -X POST http://localhost:8000/v1/extract -F "file=@documento.pdf" | jq
# ou abra a doc interativa em http://localhost:8000/docs
```

> Sem tempo para os motores nativos? A **suíte de testes** (`poetry run test`) roda
> inteira com um `FakeVLMClient` — sem rede, sem GPU, sem `serve-ocr`/`serve-vlm`.
> Para rodar a API sem os servidores nativos, deixe `DOCEXTRACT_ENABLE_FALLBACK=false`
> — mas o motor OCR (`:8111`) precisa estar de pé para extrair de documentos reais.

---

## Arquitetura

```
Documento (PDF/imagem, 1..N páginas)
   │
   ├─ ingestão        rasteriza PDF → imagens (PyMuPDF, sem poppler)
   ├─ pré-proc.       deskew + contraste + downscale (OpenCV)
   │
   ├─ (por página, em paralelo)
   │     ├─ motor      PaddleOCR-VL nativo (Metal, :8111) → Markdown           [HTTP local]
   │     ├─ layout     PP-DocLayoutV3 nativo (PaddleX, CPU) → regiões + bbox    [in-process, estágio 1]
   │     ├─ roteador   figura/gráfico/tabela → VLM maior; região densa de campos → extração por visão
   │     └─ fallback   Qwen2.5-VL nativo (Metal, :8112) interpreta só a região  [HTTP local, sob demanda]
   │
   ├─ consolidação    remonta ordem de leitura + junta páginas
   └─ extração livre  JSON hierárquico (sem schema): texto (GBNF) ou visão p/ campos densos
```

### Os dois tiers do gateway (tudo em `clients.py`)
- **Motor ("menor")** = **PaddleOCR-VL** rodando NATIVO no Metal (servidor `mlx-vlm`
  OpenAI-compat), num venv isolado (`.mlx-ocr-venv`). O app só fala HTTP local com ele
  (`MlxOcrEngine`).
- **VLM "maior"** = **Qwen2.5-VL** rodando NATIVO no Metal (segundo servidor `mlx-vlm`,
  porta 8112, mesmo venv isolado). Acionado sob demanda: interpreta figuras/gráficos
  **e** faz a **extração por visão** das regiões densas de campos (`MlxVlmClient`).
- **Mapper (texto→JSON)** = **Qwen2.5 GGUF** via llama.cpp in-process (`LlamaCppClient`).

### Detecção de layout (estágio 1) — o que o motor OCR não faz
O **PaddleOCR-VL standalone é um reconhecedor**: transcreve texto, **ignora o prompt** e
**não emite layout** — e, em páginas visuais, chega a descartar a figura/tabela. Por isso
o app roda o estágio que falta do pipeline PaddleOCR-VL: o **PP-DocLayoutV3** (PaddleX,
CPU, in-process, ~0,9 s/página) detecta as **regiões com bbox** (texto/figura/gráfico/
tabela/…) e popula `PageResult.layout`. É esse layout que dá ao roteador algo concreto
para decidir. Opt-in via extra `layout`; se o paddle não estiver presente, o pipeline
degrada para a rede de segurança por esparsidade de texto. Veja `layout.py`.

### O roteador é o coração do desenho
Regiões densas de campos (CNH/RG/contas) — detectadas por **heurística de conteúdo**
(muitas linhas curtas + padrões de CPF/data/sequências longas de dígitos) — são marcadas
para **extração por visão** pelo VLM maior, que lê os pixels direto, em vez do mapper de
texto barato que embaralha CPF/datas. **Figuras, gráficos e tabelas**
(estas via `route_tables_to_vision`) são recortados pela bbox do layout e seguem para o
**fallback de interpretação** no VLM maior — que reconstrói a tabela em Markdown ou
interpreta o gráfico, recuperando o que o motor OCR linealizou e embaralhou. Como rede de
segurança, páginas com layout vazio e texto esparso são enviadas inteiras ao VLM maior.
Veja `decide_route` em `pipeline.py`.

### Constrained decoding (GBNF, por construção)
Na **extração de texto**, o llama.cpp compila o schema permissivo (`{"type":"object"}`)
em gramática **GBNF** (`LlamaGrammar.from_json_schema`) — JSON **válido por construção**
durante a decodificação (tier `grammar`). O servidor do VLM maior **não** tem grammar
nativo, então a **extração por visão** depende do piso pydantic-retry. Em todos
os caminhos há esse piso universal de **validação Pydantic/jsonschema + retry com reparo**
(`enforce_schema` em `clients.py`): se algo escapar, re-prompta com o erro exato até
validar — ou retorna `422`.

---

## Instalação

Pré-requisitos: Python 3.11+, Poetry 2.x e (para os motores nativos) um Mac com Apple
Silicon. Um token do HuggingFace (`HF_TOKEN`) é opcional, usado apenas para baixar os
GGUF do mapper a partir do HF Hub.

```bash
poetry run install            # deps base + dev + hooks
poetry run install-local      # extra `local` = llama-cpp-python (mapper de texto, GBNF)
poetry run install-layout     # extra `layout` = paddleocr/paddle (PP-DocLayoutV3, estágio 1)
poetry run setup-ocr          # cria o venv isolado .mlx-ocr-venv e instala o mlx-vlm
cp .env.example .env
```

Suba os dois servidores nativos (motor e VLM maior) em terminais separados e a API em outro:

```bash
poetry run serve-ocr          # motor PaddleOCR-VL nativo no Metal (HTTP local, porta 8111)
poetry run serve-vlm          # VLM maior Qwen2.5-VL nativo no Metal (HTTP local, porta 8112)
poetry run dev                # sobe a API com auto-reload
# abra http://localhost:8000/docs
```

No `.env` (destaques):

```bash
DOCEXTRACT_MLX_OCR_SERVER_URL=http://127.0.0.1:8111
DOCEXTRACT_MLX_OCR_MODEL=mlx-community/PaddleOCR-VL-4bit
DOCEXTRACT_MLX_VLM_SERVER_URL=http://127.0.0.1:8112
DOCEXTRACT_MLX_VLM_MODEL=mlx-community/Qwen2.5-VL-3B-Instruct-4bit
DOCEXTRACT_HF_TOKEN=hf_...      # opcional — só p/ baixar os GGUF do HF Hub
DOCEXTRACT_ENABLE_FALLBACK=true
DOCEXTRACT_ENABLE_VISION_MAPPING=true
```

---

## Endpoints

| Método | Rota | Descrição |
|---|---|---|
| `GET`  | `/health`, `/health/ready` | Liveness / readiness. |
| `POST` | `/v1/extract` | Extração livre: `file` → JSON hierárquico (sem schema) + Markdown consolidado. |

Aceita **PDF ou imagem** (`file`, multipart). A resposta é sempre JSON:

```bash
curl -s -X POST http://localhost:8000/v1/extract \
  -F "file=@documento.pdf" | jq
```

### Formato da resposta (`ExtractResponse`)

```jsonc
{
  "data": { /* JSON hierárquico livre — todos os campos que o pipeline extraiu */ },
  "markdown": "…",           // Markdown consolidado do documento (ordem de leitura)
  "metadata": {
    "document_kind": "pdf",
    "page_count": 3,
    "pages": [               // uma entrada por página
      { "page_index": 0, "used_fallback": false, "confidence": null, "error": null }
    ],
    "enforcement_tier": "grammar",  // "grammar" (GBNF) | "pydantic-retry" | …
    "attempts": 1,
    "elapsed_ms": 4210.5,
    "engine_model": "mlx-community/PaddleOCR-VL-4bit",
    "fallback_model": "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"
  }
}
```

Erros seguem `ErrorResponse` (`{ "error", "code", "detail" }`); se a extração não
produzir um JSON válido após os retries, a resposta retorna **`422`**.

---

## Configuração

Variáveis com prefixo `DOCEXTRACT_` (veja [.env.example](.env.example)). Destaques:

| Variável | Padrão | Papel |
|---|---|---|
| `DOCEXTRACT_HF_TOKEN` / `HF_TOKEN` | — | Token do HF Hub (opcional; só p/ baixar os GGUF). |
| `DOCEXTRACT_MLX_OCR_SERVER_URL` | `http://127.0.0.1:8111` | URL do motor OCR nativo (HTTP local). |
| `DOCEXTRACT_MLX_OCR_MODEL` | `mlx-community/PaddleOCR-VL-4bit` | Modelo do motor OCR nativo. |
| `DOCEXTRACT_MLX_VLM_SERVER_URL` | `http://127.0.0.1:8112` | URL do VLM maior nativo (HTTP local). |
| `DOCEXTRACT_MLX_VLM_MODEL` | `mlx-community/Qwen2.5-VL-3B-Instruct-4bit` | Modelo do VLM maior nativo. |
| `DOCEXTRACT_MAX_IMAGE_PX` | `2048` | **Principal alavanca de custo** (tokens visuais ∝ pixels). |
| `DOCEXTRACT_ENABLE_LAYOUT_DETECTION` | `true` | Liga/desliga o estágio 1 (PP-DocLayoutV3). |
| `DOCEXTRACT_LAYOUT_MODEL_NAME` | `PP-DocLayoutV3` | Modelo de detecção de layout (PaddleX). |
| `DOCEXTRACT_ROUTE_TABLES_TO_VISION` | `true` | Tabelas também vão ao VLM maior (recorte → Qwen). |
| `DOCEXTRACT_ENABLE_FALLBACK` | `true` | Liga/desliga o VLM maior (figuras/gráficos/tabelas). |
| `DOCEXTRACT_ENABLE_VISION_MAPPING` | `true` | Liga/desliga o mapeamento por visão (regiões densas). |

---

## Controle de custo

- **No código:** downscale ao `MAX_IMAGE_PX`, `max_tokens` enxuto, **fallback só por
  demanda** e GBNF por construção (sem retries de reparo no caminho feliz).
- **Sem inferência paga:** toda a inferência roda localmente (motor + VLM maior nativos no
  Metal + mapper llama.cpp). A suíte de testes (`poetry run test`) roda com um
  `FakeVLMClient` — sem rede, custo zero.

---

## Desenvolvimento

Todas as tarefas são entrypoints do Poetry (definidos em [scripts/tasks.py](scripts/tasks.py) —
substituem o Makefile). `poetry run help` lista todas:

| Tarefa | O que faz |
|---|---|
| `poetry run install` | Deps base + dev + hooks de pre-commit. |
| `poetry run install-local` | Extra `local` (llama-cpp-python) — mapper de texto (GBNF). |
| `poetry run install-layout` | Extra `layout` (paddleocr/paddle) — PP-DocLayoutV3 (estágio 1). |
| `poetry run setup-ocr` | Cria o venv isolado `.mlx-ocr-venv` e instala o `mlx-vlm`. |
| `poetry run serve-ocr` | Sobe o motor OCR nativo (Metal, :8111). |
| `poetry run serve-vlm` | Sobe o VLM maior nativo (Metal, :8112). |
| `poetry run dev` / `run` | Sobe a API com auto-reload / em modo produção (:8000). |
| `poetry run test` | Testes com cobertura — **custo zero, VLM mockado**. |
| `poetry run lint` / `format` / `type` | ruff (check) / ruff (format+fix) / mypy. |
| `poetry run check` | Gate completo: `lint` + `type` + `test` (paridade com CI). |
| `poetry run clean` | Remove caches e artefatos. |

### Testes

```bash
poetry run test           # pytest + cobertura (docextract)
```

Os testes ([tests/](tests/)) rodam **sem rede e sem GPU**: injetam um `FakeVLMClient`
no lugar dos motores nativos, então não precisam do `serve-ocr`/`serve-vlm` nem baixam
modelos. Cobrem a API (`test_api.py`), os clientes/`enforce_schema` (`test_clients.py`)
e o roteador/pipeline (`test_pipeline.py`).

## Estrutura

Oito módulos planos em `src/docextract/`:

```
src/docextract/
├── config.py     Settings (variáveis de ambiente DOCEXTRACT_)
├── models.py     tipos de domínio, enums e exceções
├── imaging.py    rasterização de PDF, downscale, data URL, deskew/contraste
├── layout.py     estágio 1: detecção de layout (PP-DocLayoutV3, PaddleX, CPU)
├── clients.py    motor OCR + VLM maior + mapper llama.cpp + enforce_schema + prompts
├── pipeline.py   ingestão → pré-proc. → layout → roteador → fallback → consolidação → extração livre
├── schemas.py    contrato HTTP (resposta e erro)
└── main.py       app FastAPI: rotas, dependências, erros e ciclo de vida
```
