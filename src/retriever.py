from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


# Load the existing vectorstore from disk
embeddings = HuggingFaceEmbeddings(
    model_name="paraphrase-multilingual-MiniLM-L12-v2"
)
vectorstore = Chroma(
    collection_name="alarm_rules",
    embedding_function=embeddings,
    persist_directory="../chroma_db"
)

# Create retriever — replaces your retrieve() function
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

from langchain_core.tools.retriever import create_retriever_tool

knowledge_base_tool = create_retriever_tool(
    retriever,
    name="search_knowledge_base",
    description="搜索告警处置手册，输入告警文本，返回相关处置方法和规程"
)

