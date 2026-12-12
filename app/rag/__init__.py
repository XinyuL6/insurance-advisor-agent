from langchain_openai import OpenAIEmbeddings
from langchain_milvus import Milvus, BM25BuiltInFunction
from app.core.config import settings
from app.rag.pipeline import RAGPipeline
from app.rag.retriever import ParentChunkRetriever

# 1.初始化向量模型（硅基流动，兼容 OpenAI 协议，无需本地 Ollama）
embeddings = OpenAIEmbeddings(
    model=settings.rag.embedding_model,
    api_key=settings.llm.api_key,
    base_url=settings.llm.base_url,
    dimensions=settings.rag.embedding_dimensions,
    # 第三方服务不支持 OpenAI 的 token 数组入参，必须发送原始文本
    check_embedding_ctx_length=False,
)

# 2、初始化 VectorStore，会自动创建Collection
vector_store = Milvus(
    embedding_function=embeddings,
    collection_name="insurance_collection",
    builtin_function=BM25BuiltInFunction(analyzer_params={"type": "chinese"}),
    vector_field=["dense", "sparse"],
    connection_args={"uri": settings.rag.milvus_url},
    auto_id=True,
)

# 3.创建Pipeline
rag_pipeline = RAGPipeline(vector_store)

# 4.创建Retriever
retriever = ParentChunkRetriever(vector_store)


# 5.关闭资源
def close_rag():
    rag_pipeline.close()
    vector_store.client.close()

__all__ = ['pipeline', 'retriever', 'close_rag']