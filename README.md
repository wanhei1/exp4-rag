# 🔍 EXP4-RAG - 检索增强生成系统

一个基于向量检索 + 重排序的 RAG（Retrieval-Augmented Generation）系统，支持多 LLM 后端。

## 🎯 功能特性

- **文档处理**：JSONL 格式文档，句子级文本分块（可配置大小/重叠）
- **向量嵌入**：Ollama 本地 API（bge-large 模型，1024 维）
- **HNSW 向量索引**：近似最近邻检索（余弦相似度）
- **高级重排序**：TF-IDF 相似度、查询覆盖率、长度惩罚、加权组合
- **混合检索**：向量 + 关键词联合搜索
- **多 LLM 支持**：Qwen、GPT、Moonshot、本地 Llama
- **端到端评估**：LLM 生成答案 + 评分

## 🔧 技术栈

| 技术 | 说明 |
|------|------|
| OpenAI API | LLM 调用（兼容 Qwen/GPT/Moonshot） |
| Ollama | 本地嵌入模型（bge-large） |
| hnswlib | HNSW 向量索引 |
| NumPy | 数值计算 |

## 📁 项目结构

```
EXP4-RAG/
├── NaiveRAG.py                    # RAG 主流程
├── data_process.py                # 文档处理与分块
├── index.py                       # HNSW 向量索引
├── llm_client.py                  # 多 LLM 客户端
├── E2E_eval.py                    # 端到端评估
└── compare_chunking_strategies.py # 分块策略对比
```

## 🚀 运行方式

```bash
pip install hnswlib numpy requests
# 需要启动 Ollama 并加载 bge-large 模型
ollama pull bge-large
python NaiveRAG.py
```
