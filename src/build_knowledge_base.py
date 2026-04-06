from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

#文档下载
loader = DirectoryLoader(
    "../data/knowledge_base",
    glob="*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"}
)

docs = loader.load()
print(f"Loaded {len(docs)} documents")

#切割文档
splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=40
)
chunks = splitter.split_documents(docs)
print(f"Split into {len(chunks)} chunks")

#向量化模型调用
embeddings = HuggingFaceEmbeddings(
    model_name="paraphrase-multilingual-MiniLM-L12-v2"
)
#向量化处理
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="alarm_rules",
    persist_directory="../chroma_db"
)
print("Knowledge base built successfully!")