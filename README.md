# Material Suplementar — Avaliação de Recuperação (RAG)

Este pacote contém os dados de avaliação, resultados experimentais e scripts utilizados na etapa de recuperação de informação do sistema RAG (Retrieval-Augmented Generation) apresentado no artigo submetido à Revista Brasileira de Informática na Educação (RBIE).

## Estrutura de Arquivos

```text
supplementary/
├── README.md
├── data/
│   ├── benchmark_queries.csv
│   └── negative_queries.csv
├── results/
│   ├── resumo_recuperacao.csv
│   └── detalhe_recuperacao.csv
└── scripts/
    └── avaliar_recuperacao.py
```

## Descrição dos Arquivos

### 1. Dados de Avaliação (`data/`)
* **`benchmark_queries.csv`**: Conjunto de 50 consultas validadas (`Direta` e `Reformulada`) com resposta presente na base documental, acompanhadas do respectivo gabarito (`documento_esperado` e `pagina_esperada`).
* **`negative_queries.csv`**: Conjunto de 4 consultas negativas (fora do escopo da base documental) utilizadas para avaliar a capacidade de rejeição de falsos positivos e calcular a métrica de separabilidade.

### 2. Resultados Experimentais (`results/`)
* **`resumo_recuperacao.csv`**: Métricas consolidadas por estratégia de busca (A: ChromaDB padrão, A2: ChromaDB cosseno, B: BM25, C: Híbrido A+B, D: Multilingual-E5-Small, E: Híbrido D+B). Inclui Hit@1, Hit@3, Hit@15, MRR@3, MRR@15, desagregação por tipo de pergunta e pontuação de separabilidade.
* **`detalhe_recuperacao.csv`**: Resultados granulares por consulta e variante, contendo indicadores binários de acerto, Reciprocal Rank (RR@3 e RR@15) e os 3 trechos mais bem ranqueados (`top1`, `top2`, `top3`).

### 3. Scripts (`scripts/`)
* **`avaliar_recuperacao.py`**: Script em Python que realiza a segmentação dos documentos PDF (chunks de 1000 caracteres com sobreposição de 200), executa todas as variantes de indexação/busca na mesma base e exporta os relatórios em CSV.

## Como Reproduzir os Experimentos

1. Instale as dependências necessárias:
   ```bash
   pip install numpy pypdf chromadb sentence-transformers
   ```
2. Posicione os arquivos PDF da base documental no diretório `diretrizes_escola_rag/` (ou especifique o caminho via `--pasta`).
3. Execute o script de avaliação:
   ```bash
   python scripts/avaliar_recuperacao.py --pasta diretrizes_escola_rag
   ```
