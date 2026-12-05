# Scripts de Avaliação — Etapa de Recuperação (RAG)

Este diretório contém o script utilizado para executar os experimentos de busca vetorial, lexical (BM25) e híbrida (RRF), bem como o cálculo das métricas de avaliação (*Hit@1*, *Hit@3*, *Hit@15*, *MRR@3*, *MRR@15* e *Separabilidade*).

## Arquivo Principal
- `avaliar_recuperacao.py`: Realiza a leitura e fragmentação dos documentos PDF (`tam=1000`, `sobre=200`), executa as consultas do benchmark e gera automaticamente os arquivos `resumo_recuperacao.csv` e `detalhe_recuperacao.csv`.

## Dependências
Instale as bibliotecas necessárias via `pip`:

```bash
pip install numpy pypdf chromadb sentence-transformers
```

*(Opcional, apenas caso deseje executar as variantes com embeddings via API do Gemini: `pip install google-genai` e defina a variável de ambiente `GEMINI_API_KEY`.)*

## Como Executar
A partir da raiz do projeto, com os documentos PDF originais da base armazenados na pasta `diretrizes_escola_rag/` (ou indicando outro caminho via `--pasta`):

```bash
python scripts/avaliar_recuperacao.py --pasta diretrizes_escola_rag
```
