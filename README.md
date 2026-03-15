# ATPVE Extractor

Bundle autocontido para extracao de dados de ATPVe/CRV usando um modelo local GLM-OCR.

Aceita como entrada PDF ou imagem isolada, como `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tif` e `.tiff`.

O projeto foi pensado para rodar offline: o modelo fica nesta propria pasta e o script nao depende de API externa.

Importante: o arquivo `model.safetensors` nao fica versionado no GitHub deste projeto porque o tamanho excede o limite do GitHub LFS. Depois de clonar o repositorio, copie esse arquivo manualmente para a raiz do projeto.

## Requisitos

- Python **3.12.10** recomendado
- Linux Ubuntu 22.04+ ou 24.04+ (principal alvo deste README)
- Espaco em disco suficiente para o ambiente Python e para o arquivo `model.safetensors`
- GPU CUDA e opcional; se nao houver GPU, o script roda em CPU

Se voce estiver em Ubuntu e nao quiser depender do Python do sistema, a opcao com `conda` abaixo costuma ser a mais simples.

## Conteudo da pasta

- `atpve_extractor.py`: CLI e API Python para extracao.
- `__init__.py`: exporta `extract_atpve` e o alias compativel `extract_atpve_from_pdf`.
- `requirements.txt`: dependencias Python.
- `model.safetensors`: pesos do modelo local, copiados manualmente para esta pasta apos o clone.
- `config.json`, `generation_config.json`, `preprocessor_config.json`, `tokenizer_config.json`, `tokenizer.json`, `chat_template.jinja`: arquivos necessarios do modelo.

## Rodando no Ubuntu com `venv`

Entre na pasta do projeto:

```bash
cd /caminho/para/atpve_extractor
```

Confirme a versao do Python:

```bash
python3.12 --version
```

Se o comando acima nao existir:

- no Ubuntu 24.04, instale o Python 3.12 pelos pacotes da distribuicao;
- no Ubuntu 22.04, o caminho mais pratico costuma ser usar `conda` em vez de insistir no Python do sistema.

Crie e ative um ambiente virtual:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Atualize o `pip` e instale as dependencias:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Execute o extrator:

```bash
python atpve_extractor.py --atpve /caminho/para/ATPVE.pdf
```

Se quiser salvar o JSON em arquivo:

```bash
python atpve_extractor.py --atpve /caminho/para/ATPVE.pdf > resultado.json
```

Para acompanhar logs detalhados:

```bash
python atpve_extractor.py --atpve /caminho/para/ATPVE.pdf --verbose
```

Tambem funciona com imagem:

```bash
python atpve_extractor.py --atpve /caminho/para/ATPVE.jpg --verbose
```

## Rodando no Ubuntu com `conda`

Este fluxo e util quando voce quer evitar diferencas entre versoes do Python do sistema, principalmente no Linux.

Assumindo que `conda` ja esteja instalado:

```bash
cd /caminho/para/atpve_extractor
conda create -n atpve-extractor python=3.12.10 -y
conda activate atpve-extractor
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Depois execute normalmente:

```bash
python atpve_extractor.py --atpve /caminho/para/ATPVE.pdf
```

Para forcar CPU:

```bash
python atpve_extractor.py --atpve /caminho/para/ATPVE.pdf --device cpu
```

Para forcar CUDA, se seu ambiente ja estiver com PyTorch e drivers compativeis:

```bash
python atpve_extractor.py --atpve /caminho/para/ATPVE.pdf --device cuda --verbose
```

## Parametros principais da CLI

- `--atpve`: caminho do arquivo de entrada, em PDF ou imagem. Obrigatorio.
- `--model-path`: diretorio do modelo local. O padrao ja aponta para esta pasta.
- `--max-attempts`: numero maximo de tentativas. Padrao: `3`.
- `--dpi`: resolucao usada para renderizar PDFs. Ignorado quando a entrada ja e imagem. Padrao: `200`.
- `--max-new-tokens`: limite de tokens da resposta do modelo. Padrao: `2048`.
- `--device`: `auto`, `cpu` ou `cuda`. Padrao: `auto`.
- `--verbose`: envia logs detalhados para `stderr`, mantendo o JSON limpo em `stdout`, incluindo o tempo total ate concluir a tarefa e gerar o JSON final.

Exemplo mais completo:

```bash
python atpve_extractor.py \
  --atpve /caminho/para/ATPVE.pdf \
  --device auto \
  --dpi 200 \
  --max-attempts 3 \
  --verbose
```

## Uso via Python

Se sua aplicacao Python estiver um nivel acima desta pasta:

```python
from atpve_extractor import extract_atpve

resultado = extract_atpve("/caminho/para/ATPVE.pdf")
print(resultado)
```

Se preferir importar o arquivo diretamente:

```python
from atpve_extractor.atpve_extractor import extract_atpve

resultado = extract_atpve("/caminho/para/ATPVE.jpg")
```

## Observacoes

- O modelo e carregado localmente a partir desta pasta.
- Nao e necessario informar `--model-path` no bundle padrao.
- Quando a entrada for um PDF digital com camada de texto, o script tenta primeiro a extracao direta do proprio PDF, o que costuma reduzir o tempo de execucao de dezenas de segundos para uma fracoes de segundo.
- O script tenta ate 3 vezes quando houver falha de extracao ou validacao.
- Se a camada de texto nao existir, vier incompleta ou nao gerar um payload confiavel, o fluxo cai automaticamente no OCR com o modelo local.
- Quando a entrada for imagem, o fluxo vai direto para o OCR.
- Em `--device auto`, o script usa CUDA se estiver disponivel; caso contrario, cai para CPU.
- `--verbose` mostra logs de deteccao de GPU/CPU, carga do modelo, preparo do PDF/imagem, OCR bruto, payload intermediario e o tempo total de execucao ate o JSON final.
- Em maquinas sem GPU, a inferencia pode ficar significativamente mais lenta.

## Windows

Se voce estiver no Windows, o fluxo continua suportado:

```powershell
cd atpve_extractor
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python atpve_extractor.py --atpve "C:\Users\daniel\Downloads\ATPVE.pdf"
```
