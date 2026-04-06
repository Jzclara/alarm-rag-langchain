# Alarm RAG System (LangChain)

基于 LangChain 构建的能源行业告警智能分析系统，结合规则引擎与 RAG 检索增强生成，对工业告警进行严重等级判定和处置建议输出。

## 项目结构

```
alarm_rag_Langchain/
├── data/
│   ├── alarm_input.csv          # 告警输入数据
│   └── knowledge_base/          # 告警处置知识库（txt）
├── src/
│   ├── cleaner.py               # 数据清洗
│   ├── rule_engine.py           # 规则引擎（严重等级 + 告警类型判定）
│   ├── build_knowledge_base.py  # 构建向量知识库
│   ├── retriever.py             # 检索模块（混合检索 + Rerank）
│   ├── generator.py             # LLM 生成模块
│   ├── pipeline.py              # 完整推理流水线
│   └── eval.py                  # 评测脚本
├── output/
│   ├── pipeline_result.json     # 推理结果
│   └── eval_result.json         # 评测结果
├── .env.example                 # 环境变量示例
└── requirements.txt
```

## 技术栈

| 模块 | 技术 |
|---|---|
| 文档加载 | LangChain DirectoryLoader |
| 文本切割 | RecursiveCharacterTextSplitter |
| 向量化 | HuggingFace paraphrase-multilingual-MiniLM-L12-v2 |
| 向量库 | ChromaDB |
| 关键词检索 | BM25Retriever |
| 混合检索 | EnsembleRetriever (BM25 40% + 向量 60%) |
| 重排序 | CrossEncoder BAAI/bge-reranker-base |
| LLM | 腾讯混元 (hunyuan-lite) via OpenAI 兼容接口 |
| 链式调用 | LangChain LCEL |

## 评测结果

| 阶段 | LLM 准确率 | Rule Engine |
|---|---|---|
| 基线（纯向量检索） | 6/10 | 10/10 |
| 混合检索（BM25 + 向量） | 5/10 | 10/10 |
| 混合检索 + Rerank | 7/10 | 10/10 |
| HyDE 实验（不适合本数据集） | 5/10 | 10/10 |

最终采用方案：**混合检索 + CrossEncoder Rerank**，LLM 准确率 7/10。

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

复制 `.env.example` 为 `.env`，填入你的 API Key：

```bash
cp .env.example .env
```

```
HUNYUAN_API_KEY=你的key
```

### 3. 构建知识库

```bash
cd src
python build_knowledge_base.py
```

### 4. 运行评测

```bash
python eval.py
```

### 5. 运行推理流水线

```bash
python pipeline.py
```

## RAG 流程

```
告警输入
    ↓
数据清洗（cleaner.py）
    ↓
规则引擎预判（rule_engine.py）
    ↓
混合检索（BM25 + 向量）
    ↓
CrossEncoder 重排序
    ↓
LLM 生成处置建议（generator.py）
    ↓
输出 JSON（severity / suggestion / evidence）
```
