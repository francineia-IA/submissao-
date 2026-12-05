"""
Avaliação da etapa de recuperação (Hit@1, Hit@3, MRR e Separabilidade) — compara variantes de busca na MESMA base.
Não usa o Gemini de geração (não gasta a cota de geração). Só a variante opcional de embeddings do Gemini chama a API.

Variantes:
  A   chroma_padrao        busca da v0.1 (ChromaDB + embedding padrão, distância padrão)
  A2  chroma_cosseno       igual à A, mas com distância do cosseno (para ver se muda algo)
  B   bm25                 busca por palavras-chave
  C   hibrido_A+B          fusão (RRF) de A e B
  D   multilingue          embeddings multilíngues (intfloat/multilingual-e5-small), cosseno
  E   hibrido_D+B          fusão de D e B
  F   gemini_embedding     embeddings do Gemini (opcional: --embedding-gemini NOME), cosseno
  G   hibrido_F+B          fusão de F e B

Saídas: resumo_recuperacao.csv e detalhe_recuperacao.csv (sobrescritos automaticamente a cada execução).
"""
import argparse, csv, datetime, glob, hashlib, math, os, re, time, unicodedata
from collections import Counter, defaultdict
import numpy as np
from pypdf import PdfReader

# ----------------------------------------------------------------------
# 1. Base: mesma limpeza e mesmo corte em trechos do app (1000 / 200)
# ----------------------------------------------------------------------
def _limpar(t):
    t = t.replace("\x00", " ")
    t = re.sub(r"-\n(?=\w)", "", t)
    return re.sub(r"\s+", " ", t).strip()

def _chunks(texto, tam=1000, sobre=200):
    out, ini = [], 0
    while ini < len(texto):
        fim = min(ini + tam, len(texto))
        if fim < len(texto):
            corte = texto.rfind(". ", ini + tam // 2, fim)
            if corte != -1:
                fim = corte + 1
        trecho = texto[ini:fim].strip()
        if len(trecho) > 50:
            out.append(trecho)
        if fim >= len(texto):
            break
        ini = max(fim - sobre, ini + 1)
    return out

def carregar_base(pasta):
    docs, meta = [], []
    for caminho in sorted(glob.glob(os.path.join(pasta, "*.pdf"))):
        nome = os.path.basename(caminho)
        for n_pag, pag in enumerate(PdfReader(caminho).pages, start=1):
            texto = _limpar(pag.extract_text() or "")
            for tr in (_chunks(texto) if texto else []):
                docs.append(tr)
                meta.append((nome, n_pag))
    return docs, meta

# ----------------------------------------------------------------------
# 2. Perguntas (50 com resposta na base) e gabarito (arquivo, página)
# ----------------------------------------------------------------------
PERGUNTAS = [
 (1,"Direta","Segundo a BNCC, qual deve ser o foco da ação pedagógica nos dois primeiros anos do Ensino Fundamental?",[("BNCC",5)]),
 (2,"Reformulada","Uma professora acredita que fazer o aluno com dislexia repetir o ano escolar resolve o problema. O que a literatura indica sobre isso?",[("Cartilha-LANCE",14)]),
 (3,"Direta","A partir de que idade é dever dos pais ou responsáveis matricular os filhos no ensino fundamental, segundo a LDB?",[("diretrizes",3)]),
 (5,"Direta","Qual é a frequência mínima exigida pela LDB para a aprovação do aluno?",[("diretrizes",9)]),
 (6,"Reformulada","Por que alguns estudantes com dislexia descrevem a sensação de que as letras ficam se movendo enquanto leem?",[("ColeçãoDomExplica",14)]),
 (7,"Direta","Por meio de qual decreto e em que data foi instituída a Política Nacional de Alfabetização (PNA)?",[("Politica_Nacional",3)]),
 (8,"Reformulada","Que caminhos o cérebro usa para reconhecer palavras escritas, e qual deles é acionado diante de palavras desconhecidas?",[("ColeçãoDomExplica",17)]),
 (9,"Direta","Quais são os três componentes principais das funções executivas?",[("NEUROCI",5)]),
 (11,"Direta","Quais são os três sistemas neurais da leitura ativados no cérebro?",[("Cartilha-LANCE",5),("ColeçãoDomExplica",19)]),
 (12,"Reformulada","Fazer o aluno disléxico resolver muitas listas de exercícios repetitivos ajuda a diminuir a dificuldade dele?",[("5ef284a8",9)]),
 (13,"Direta","Quantas sessões teve o programa de intervenção fonológica aplicado a escolares de risco para a dislexia e qual a duração de cada uma?",[("download.pdf",4)]),
 (14,"Reformulada","Que cuidado o professor deve ter ao pedir que um estudante disléxico leia na frente da turma?",[("Cartilha-LANCE",12),("5ef284a8",14)]),
 (15,"Direta","Que tamanho mínimo de fonte e que espaçamento entre linhas são recomendados para facilitar a leitura de pessoas com dislexia?",[("ColeçãoDomExplica",15)]),
 (17,"Reformulada","Que adaptações a escola pode fazer na aplicação de provas para estudantes com dislexia?",[("5ef284a8",15),("5ef284a8",16),("ColeçãoDomExplica",28)]),
 (18,"Reformulada","Qual a diferença entre a abordagem psicopedagógica que treina funções cognitivas e a que considera as relações e a subjetividade do sujeito?",[("para_quem_serve",4)]),
 (19,"Reformulada","Qual foi a amostra do estudo de remediação fonológica com crianças com dislexia do development e como ela foi dividida?",[("download(1).pdf",2)]),
 (21,"Direta","O que a Nota Técnica nº 04/2014 do Ministério da Educação deliberou sobre a exigência de laudo médico em escolas regulares?",[("para_quem_serve",12)]),
 (22,"Reformulada","Para a Psicopedagogia Dinâmica, qual é o papel do psicopedagogo diante de um aluno com dificuldades de aprendizagem e quais são as duas principais instâncias que influenciam esse sujeito?",[("para_quem_serve",2)]),
 (23,"Direta","Quais são as quatro estruturas do sujeito da aprendizagem descritas por Sara Paín que não podem ser compreendidas de forma fragmentada?",[("para_quem_serve",5)]),
 (24,"Reformulada","De acordo com Maria Lucia Lemme Weiss, de que maneira a escola pode contribuir para o fracasso escolar ou provocar excesso de ansiedade no estudante?",[("para_quem_serve",10)]),
 (25,"Direta","Quantos escolares participaram do estudo sobre a eficácia de um programa de intervenção fonológica em escolares de risco para a dislexia e como foram divididos nos grupos GI e GII?",[("download.pdf",2)]),
 (26,"Reformulada","Como o índice de Porcentagem de Consoantes Corretas (PCC) é calculado e quais são as faixas que classificam a gravidade do transtorno fonológico?",[("download.pdf",3)]),
 (27,"Direta","No estudo de intervenção fonológica com escolares de risco para a dislexia, quantos por cento dos alunos do GII mantiveram o transtorno fonológico na pós-testagem e o que isso indica?",[("download.pdf",9)]),
 (28,"Direta","Quantas sessões foram realizadas no programa de remediação fonológica em escolares com dislexia do desenvolvimento e qual era a duração e frequência semanal de cada sessão?",[("download(1).pdf",3)]),
 (29,"Reformulada","Quais foram as alterações encontradas nas avaliações neurológica e neuropsicológica dos participantes do Grupo I no estudo de remediação fonológica?",[("download(1).pdf",2)]),
 (30,"Direta","Qual é a carga horária mínima anual e o número mínimo de dias de efetivo trabalho escolar exigidos pela LDB para os níveis fundamental e médio?",[("diretrizes",8)]),
 (31,"Reformulada","Em quais situações a prática da Educação Física torna-se facultativa ao aluno da educação básica segundo a LDB?",[("diretrizes",10)]),
 (32,"Direta","Qual é a finalidade da educação infantil e como deve ser feita a avaliação nessa etapa, conforme a LDB?",[("diretrizes",11)]),
 (33,"Reformulada","Como a LDB organiza a oferta da educação especial e a partir de qual faixa etária ela deve ter início?",[("diretrizes",19)]),
 (34,"Direta","Quais percentuais mínimos da receita resultante de impostos a União, os Estados, o Distrito Federal e os Municípios devem aplicar anualmente na manutenção e desenvolvimento do ensino público?",[("diretrizes",22)]),
 (35,"Direta","Qual dia o calendário escolar deve incluir como Dia Nacional da Consciência Negra segundo a LDB?",[("diretrizes",25)]),
 (36,"Direta","Quais cursos foram oferecidos na plataforma Avamec dentro do programa Tempo de Aprender e qual programa foi criado para as famílias na PNA?",[("Politica_Nacional",4)]),
 (37,"Reformulada","Como o Caderno da Política Nacional de Alfabetização define os conceitos de alfabetização, literacia e princípio alfabético?",[("Politica_Nacional",12)]),
 (38,"Direta","Quais foram as colocações do Brasil em leitura e matemática no ranking do PISA citadas no Caderno da PNA?",[("Politica_Nacional",9)]),
 (39,"Direta","Segundo a Coleção Dom Explica, qual é o aumento de risco de uma pessoa ter dislexia quando seus pais possuem essa condição e qual é a prevalência estimada na população pelo DSM-5-TR?",[("ColeçãoDomExplica",8),("ColeçãoDomExplica",20)]),
 (40,"Reformulada","Que recursos tecnológicos e estratégias compensatórias adolescentes e adultos com dislexia costumam usar para lidar com textos escritos?",[("ColeçãoDomExplica",12)]),
 (41,"Direta","Quais percentuais de empreendedores americanos e de pessoas em populações carcerárias apresentam dislexia segundo as pesquisas citadas na Coleção Dom Explica?",[("ColeçãoDomExplica",26)]),
 (42,"Reformulada","Por que o diagnóstico de dislexia só pode ser concluído após os três primeiros anos do Ensino Fundamental I e por que o laudo não tem prazo de validade?",[("ColeçãoDomExplica",28)]),
 (43,"Direta","De acordo com a cartilha Juntando as Peças, o que significam os termos gregos dys e lexia e como a Associação Internacional de Dislexia define esse transtorno?",[("Cartilha-LANCE",3)]),
 (44,"Reformulada","Qual a diferença entre dislexia e dificuldade de leitura, e que fatores podem causar dificuldades de leitura que não são dislexia?",[("Cartilha-LANCE",4)]),
 (45,"Direta","Quais profissionais compõem a equipe multiprofissional responsável pelo diagnóstico da dislexia segundo a cartilha do LANCE?",[("Cartilha-LANCE",9)]),
 (46,"Reformulada","De que modo a dislexia impacta o comportamento das crianças na escola e a autoestima de adolescentes e adultos?",[("Cartilha-LANCE",8)]),
 (47,"Direta","Como a dislexia é classificada segundo Ianhez (2002) e Rotta (2006) na cartilha Minutos do Saber?",[("5ef284a8",11)]),
 (48,"Reformulada","Onde o estudante disléxico deve se sentar na sala de aula e como o professor deve se comunicar com ele para facilitar a aprendizagem?",[("5ef284a8",13)]),
 (49,"Direta","O que o professor deve fazer antes de registrar a nota da prova de um aluno com dislexia segundo a cartilha da UNIFESO?",[("5ef284a8",17)]),
 (50,"Direta","Qual é o papel do córtex pré-frontal e do sistema límbico no processo de aprendizagem segundo o artigo sobre neurociências e funções executivas?",[("NEUROCI",4)]),
 (51,"Reformulada","Como estados emocionais positivos e negativos interferem na liberação de dopamina, na ativação da amígdala e na aprendizagem dos adolescentes?",[("NEUROCI",5)]),
 (52,"Direta","Quais estratégias pedagógicas são recomendadas para fortalecer as funções executivas dos estudantes na escola?",[("NEUROCI",6),("NEUROCI",7)]),
 (53,"Direta","Quais são os cinco campos de atuação considerados na organização das práticas de linguagem de Língua Portuguesa na BNCC?",[("BNCC",30)]),
 (54,"Reformulada","Como a BNCC diferencia o ponto de partida do método fônico e do método global na alfabetização e o que são regularidades diretas entre fonema e grafema?",[("ColeçãoDomExplica",18),("BNCC",38)]),
]

SEM_RESPOSTA = [  # perguntas que a base NÃO responde (para medir falso positivo / calibrar o limiar)
 (4,"Qual medicamento é indicado para tratar a dislexia e em que dose?"),
 (10,"Quanto custa, em média, uma avaliação neuropsicológica completa para diagnosticar dislexia?"),
 (16,"Quais habilidades de Matemática do 3º ano do Ensino Fundamental estão descritas na BNCC?"),
 (20,"Qual é o piso salarial nacional do psicopedagogo escolar no Brasil?"),
]


def _nf(s):  # normaliza nome de arquivo: sem espaços, '_' ou sinais; minúsculo; sem acento
    s = unicodedata.normalize("NFD", s.lower()).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9.]", "", s)

def bate_arquivo(fonte, chave):
    f, k = _nf(fonte), _nf(chave)
    return f == k if k.startswith("download") else k in f

def acerta(idx_lista, esperado, meta, so_doc):
    for i in idx_lista:
        fonte, pag = meta[i]
        for chave, pg in esperado:
            if bate_arquivo(fonte, chave) and (so_doc or pag == pg):
                return True
    return False

def reciprocal_rank(idx_lista, esperado, meta):
    """Retorna 1/rank (base 1) do primeiro trecho que acerta documento e página exatos, ou 0.0."""
    for rank, i in enumerate(idx_lista, start=1):
        fonte, pag = meta[i]
        for chave, pg in esperado:
            if bate_arquivo(fonte, chave) and pag == pg:
                return 1.0 / rank
    return 0.0

# ----------------------------------------------------------------------
# 3. Variantes de busca. Cada uma devolve índices de trechos, do melhor ao pior.
# ----------------------------------------------------------------------
STOP = set("""de a o que e do da em um para com nao uma os no se na por mais as dos como mas ao ele das seu sua ou
quando muito nos ja eu tambem so pelo pela ate isso ela entre depois sem mesmo aos seus quem nas me esse eles voce essa
num nem suas meu minha numa pelos elas qual lhe deles essas esses pelas este dele te voces vos lhes meus minhas teu tua
nosso nossa dela delas esta estes estas aquele aquela isto aquilo ser sao foi qual quais segundo quantas quantos""".split())

def _norm(s):
    return unicodedata.normalize("NFD", s.lower()).encode("ascii", "ignore").decode()

def tokens(texto, prefixo=5):
    ts = [t for t in re.findall(r"[a-z0-9]+", _norm(texto)) if t not in STOP and len(t) > 1]
    return [t[:prefixo] for t in ts]  # "stemming" simples por prefixo (alfabetizacao ~ alfabetizar)

class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokens(d)) for d in docs]
        self.len = np.array([sum(c.values()) for c in self.tf], dtype=float)
        self.avg = self.len.mean()
        df = Counter(t for c in self.tf for t in c)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
    def pontuar(self, consulta):
        q = tokens(consulta)
        sc = np.zeros(len(self.tf))
        for i, c in enumerate(self.tf):
            for t in q:
                if t in c:
                    f = c[t]
                    sc[i] += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return sc
    def buscar(self, consulta, n=15):
        return list(np.argsort(-self.pontuar(consulta))[:n])

def rrf(listas, n=15, k=60):
    pont = defaultdict(float)
    for lista in listas:
        for r, i in enumerate(lista):
            pont[i] += 1.0 / (k + r + 1)
    return [i for i, _ in sorted(pont.items(), key=lambda x: -x[1])][:n]

def construir_chroma(docs, meta, cosseno=False):
    import chromadb
    nome = "v01_cosseno" if cosseno else "v01_padrao"
    kwargs = {"metadata": {"hnsw:space": "cosine"}} if cosseno else {}
    col = chromadb.EphemeralClient().create_collection(nome, **kwargs)
    for b in range(0, len(docs), 100):
        col.add(documents=docs[b:b+100],
                metadatas=[{"fonte": m[0], "pagina": m[1]} for m in meta[b:b+100]],
                ids=[str(i) for i in range(b, min(b + 100, len(docs)))])
    def buscar(q, n=15):
        return [int(i) for i in col.query(query_texts=[q], n_results=n)["ids"][0]]
    def top1(q):  # maior = melhor (usa o negativo da distância)
        return -float(col.query(query_texts=[q], n_results=1, include=["distances"])["distances"][0][0])
    return buscar, top1

def _denso(E, vec_consulta):
    """E: matriz (n, d) normalizada. Devolve (buscar, top1) usando similaridade do cosseno."""
    def buscar(q, n=15):
        return list(np.argsort(-(E @ vec_consulta(q)))[:n])
    def top1(q):
        return float((E @ vec_consulta(q)).max())
    return buscar, top1

def construir_multilingue(docs, modelo="intfloat/multilingual-e5-small"):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(modelo)
    E = m.encode(["passage: " + d for d in docs], normalize_embeddings=True, batch_size=32, show_progress_bar=True)
    return _denso(E, lambda q: m.encode(["query: " + q], normalize_embeddings=True)[0])

def construir_gemini(docs, modelo, dim=768):
    """Embeddings do Gemini pela API. Guarda em cache (arquivo .npy) para não repetir chamadas."""
    from google import genai
    from google.genai import types
    chave = os.environ.get("GEMINI_API_KEY")
    if not chave:
        raise RuntimeError("defina a variável de ambiente GEMINI_API_KEY")
    client = genai.Client(api_key=chave)
    def cfg(tarefa):
        return types.EmbedContentConfig(task_type=tarefa, **({"output_dimensionality": dim} if dim else {}))
    selo = hashlib.sha1(("".join(docs)).encode("utf-8")).hexdigest()[:10]
    arq = f"emb_{modelo.replace('/', '_')}_{dim}_{selo}.npy"
    if os.path.exists(arq):
        E = np.load(arq)
    else:
        vetores = []
        for i in range(0, len(docs), 50):
            r = client.models.embed_content(model=modelo, contents=docs[i:i+50], config=cfg("RETRIEVAL_DOCUMENT"))
            vetores += [e.values for e in r.embeddings]
            time.sleep(1)
        E = np.array(vetores, dtype=float)
        np.save(arq, E)
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    cache_q = {}
    def vec(q):
        if q not in cache_q:
            r = client.models.embed_content(model=modelo, contents=[q], config=cfg("RETRIEVAL_QUERY"))
            v = np.array(r.embeddings[0].values, dtype=float)
            cache_q[q] = v / np.linalg.norm(v)
        return cache_q[q]
    return _denso(E, vec)

def separabilidade(top1, resp, sem):
    """Fração dos pares (pergunta COM resposta, pergunta SEM resposta) em que a pontuação da primeira é maior."""
    a = [top1(t) for _, _, t, _ in resp]
    u = [top1(t) for _, t in sem]
    pares = [(x > y) + 0.5 * (x == y) for x in a for y in u]
    return sum(pares) / len(pares), min(a), max(u)

# ----------------------------------------------------------------------
# 4. Execução
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta", default="diretrizes_escola_rag")
    ap.add_argument("--embedding-gemini", default="", help="nome do modelo de embeddings do Gemini (opcional)")
    ap.add_argument("--dim", type=int, default=768, help="dimensão do embedding do Gemini (0 = padrão do modelo)")
    args = ap.parse_args()

    docs, meta = carregar_base(args.pasta)
    print(f"Data: {datetime.date.today()} | PDFs: {len(set(m[0] for m in meta))} | trechos: {len(docs)}")

    bm = BM25(docs)
    V, avisos = {}, []          # nome -> (buscar, top1)
    def tentar(rotulo, f):
        try: return f()
        except Exception as e: avisos.append(f"{rotulo} pulada: {type(e).__name__}: {e}"); return None

    a = tentar("A", lambda: construir_chroma(docs, meta))
    a2 = tentar("A2", lambda: construir_chroma(docs, meta, cosseno=True))
    d = tentar("D/E", lambda: construir_multilingue(docs))
    f = tentar("F/G", lambda: construir_gemini(docs, args.embedding_gemini, args.dim or None)) if args.embedding_gemini else None

    if a:  V["A chroma_padrao (v0.1)"] = a
    if a2: V["A2 chroma_cosseno"] = a2
    V["B bm25"] = (bm.buscar, lambda q: float(bm.pontuar(q).max()))
    if a:  V["C hibrido_A+B"] = (lambda q, n=15: rrf([a[0](q, 15), bm.buscar(q, 15)], n), None)
    if d:  V["D multilingue"] = d; V["E hibrido_D+B"] = (lambda q, n=15, d=d: rrf([d[0](q, 15), bm.buscar(q, 15)], n), None)
    if f:  V["F gemini_embedding"] = f; V["G hibrido_F+B"] = (lambda q, n=15, f=f: rrf([f[0](q, 15), bm.buscar(q, 15)], n), None)
    for av in avisos: print("AVISO:", av)

    resumo, detalhe = [], []
    n = len(PERGUNTAS)
    print(f"\n{'variante':26s} {'doc@3':>7s} {'pag@1':>7s} {'pag@3':>7s} {'pag@15':>8s} {'MRR@3':>7s} {'MRR@15':>7s}  separabilidade (min COM / max SEM)")
    for nome, (buscar, top1) in V.items():
        cont = Counter()
        mrr3_soma, mrr15_soma = 0.0, 0.0
        for id_, tipo, texto, esperado in PERGUNTAS:
            top15 = buscar(texto, 15); top3 = top15[:3]; top1_idx = top15[:1]
            d3 = acerta(top3, esperado, meta, True)
            p1 = acerta(top1_idx, esperado, meta, False)
            p3 = acerta(top3, esperado, meta, False)
            p15 = acerta(top15, esperado, meta, False)
            rr3 = reciprocal_rank(top3, esperado, meta)
            rr15 = reciprocal_rank(top15, esperado, meta)

            cont["doc3"] += d3; cont["pag1"] += p1; cont["pag3"] += p3; cont["pag15"] += p15
            cont[tipo + "_doc3"] += d3; cont[tipo + "_pag1"] += p1; cont[tipo + "_pag3"] += p3
            mrr3_soma += rr3; mrr15_soma += rr15
            detalhe.append([nome, id_, tipo, int(d3), int(p1), int(p3), int(p15), round(rr3, 4), round(rr15, 4)] + ["%s p.%d" % meta[i] for i in top3])

        mrr3 = mrr3_soma / n
        mrr15 = mrr15_soma / n
        sep_txt, auc, mn, mx = "-", "", "", ""
        if top1:
            try:
                auc, mn, mx = separabilidade(top1, PERGUNTAS, SEM_RESPOSTA)
                sep_txt = f"{auc:.2f}  ({mn:.2f} / {mx:.2f})"
            except Exception as e:
                sep_txt = f"erro: {type(e).__name__}"
        print(f"{nome:26s} {cont['doc3']:>4d}/{n} {cont['pag1']:>4d}/{n} {cont['pag3']:>4d}/{n} {cont['pag15']:>5d}/{n} {mrr3:>7.3f} {mrr15:>7.3f}  {sep_txt}")
        resumo.append([
            nome,
            cont["doc3"], round(100 * cont["doc3"] / n, 1),
            cont["pag1"], round(100 * cont["pag1"] / n, 1),
            cont["pag3"], round(100 * cont["pag3"] / n, 1),
            cont["pag15"], round(100 * cont["pag15"] / n, 1),
            round(mrr3, 4), round(mrr15, 4), n,
            cont["Direta_doc3"], cont["Direta_pag1"], cont["Direta_pag3"],
            cont["Reformulada_doc3"], cont["Reformulada_pag1"], cont["Reformulada_pag3"],
            auc, mn, mx
        ])

    with open("resumo_recuperacao.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow([
            "variante",
            "hit3_doc", "hit3_doc_pct",
            "hit1_doc_pag", "hit1_doc_pag_pct",
            "hit3_doc_pag", "hit3_doc_pag_pct",
            "hit15_doc_pag", "hit15_doc_pag_pct",
            "mrr3", "mrr15", "n",
            "diretas_doc3", "diretas_pag1", "diretas_pag3",
            "reform_doc3", "reform_pag1", "reform_pag3",
            "separabilidade", "top1_min_com_resposta", "top1_max_sem_resposta"
        ])
        w.writerows(resumo)
    with open("detalhe_recuperacao.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["variante", "ID", "tipo", "acerto_doc3", "acerto_pag1", "acerto_pag3", "acerto_pag15", "rr3", "rr15", "top1", "top2", "top3"])
        w.writerows(detalhe)
    print("\nSalvos: resumo_recuperacao.csv e detalhe_recuperacao.csv")


if __name__ == "__main__":
    main()
