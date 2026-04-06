from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import CrossEncoder
from langchain_core.runnables import RunnableLambda



# ── BM25 需要原始文本块，重新加载文档 ──────────────────────────
loader = DirectoryLoader(
    "../data/knowledge_base",
    glob="*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"}
)
docs = loader.load()
splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=40)
chunks = splitter.split_documents(docs)

bm25_retriever = BM25Retriever.from_documents(chunks, k=3)

# ── 向量检索（从已有向量库加载）────────────────────────────────
embeddings = HuggingFaceEmbeddings(
    model_name="paraphrase-multilingual-MiniLM-L12-v2"
)
vectorstore = Chroma(
    collection_name="alarm_rules",
    embedding_function=embeddings,
    persist_directory="../chroma_db"
)
vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# ── 混合检索：BM25 + 向量，各占 50% ─────────────────────────────
ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, vector_retriever],
    weights=[0.4, 0.6]
)

cross_encoder = CrossEncoder("BAAI/bge-reranker-base")

#二次检索：
def rerank_fn(query: str):
    docs = ensemble_retriever.invoke(query)
    scores = cross_encoder.predict([[query, doc.page_content] for doc in docs])
    pairs = list(zip(scores, docs))
    top3 = sorted(pairs, key=lambda x: x[0], reverse=True)[:3]
    return [doc for score, doc in top3]

retriever = RunnableLambda(rerank_fn)


from langchain_core.tools.retriever import create_retriever_tool

knowledge_base_tool = create_retriever_tool(
    retriever,
    name="search_knowledge_base",
    description="搜索告警处置手册，输入告警文本，返回相关处置方法和规程"
)

