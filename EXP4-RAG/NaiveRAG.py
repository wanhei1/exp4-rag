import os
import requests
import hnswlib
import numpy as np
from typing import List, Tuple
import re
import math
import concurrent.futures


# TODO: 添加prompt，确保回答被{}包裹
# TODO：加分项，修改prompt，思考怎么样LLM更容易正确回答
naive_prompt = """
----Role----
You are a helpful language model (LLM) tasked with using texts and any necessary common knowledge to answer a given question.

----Instructions----
1. Read the given question carefully.
2. Use the provided texts to find relevant information.
3. Provide a concise and accurate answer based on the texts.
4. IMPORTANT: Wrap your final answer with curly braces like this: {your answer}
5. If you cannot find the answer in the provided texts, respond with {I don't know}

----Format----
Always format your response as follows:
Based on the provided texts, [your reasoning here]. The answer is {your final answer}.

"""


class AdvancedReranker:
    """高级重排序器"""

    def __init__(self):
        self.stopwords = {
            "the",
            "a",
            "an",
            "and",
            "or",
            "but",
            "in",
            "on",
            "at",
            "to",
            "for",
            "of",
            "with",
            "by",
            "is",
            "are",
            "was",
            "were",
            "be",
            "been",
            "have",
            "has",
            "had",
            "do",
            "does",
            "did",
            "will",
            "would",
            "could",
            "should",
        }

    def rerank_documents(
        self, query: str, documents: List[str], scores: List[float]
    ) -> List[Tuple[str, float]]:
        """使用多种策略对检索到的文档进行重排序"""
        # 1. 计算TF-IDF相似度
        tfidf_scores = self._compute_tfidf_similarity(query, documents)

        # 2. 计算查询词覆盖率
        coverage_scores = self._compute_query_coverage(query, documents)

        # 3. 计算文档长度奖励
        length_scores = self._compute_length_penalty(documents)

        # 4. 组合得分
        final_scores = []
        for i in range(len(documents)):
            # 加权组合多个得分
            combined_score = (
                0.4 * scores[i]  # 原始向量相似度
                + 0.3 * tfidf_scores[i]  # TF-IDF相似度
                + 0.2 * coverage_scores[i]  # 查询覆盖率
                + 0.1 * length_scores[i]  # 长度奖励
            )
            final_scores.append(combined_score)

        # 按得分排序
        ranked_docs = list(zip(documents, final_scores))
        ranked_docs.sort(key=lambda x: x[1], reverse=True)
        return ranked_docs

    def _compute_tfidf_similarity(
        self, query: str, documents: List[str]
    ) -> List[float]:
        """计算TF-IDF相似度"""
        query_terms = self._tokenize(query.lower())

        # 计算文档频率
        doc_freq = {}
        all_docs_terms = []

        for doc in documents:
            doc_terms = set(self._tokenize(doc.lower()))
            all_docs_terms.append(doc_terms)
            for term in doc_terms:
                doc_freq[term] = doc_freq.get(term, 0) + 1

        scores = []
        for doc_terms in all_docs_terms:
            score = 0
            for term in query_terms:
                if term in doc_terms:
                    # TF-IDF简化计算
                    tf = 1  # 简化：出现即为1
                    idf = math.log(len(documents) / (doc_freq.get(term, 1) + 1))
                    score += tf * idf
            scores.append(score)

        # 归一化
        max_score = max(scores) if scores else 1
        return [s / max_score for s in scores]

    def _compute_query_coverage(self, query: str, documents: List[str]) -> List[float]:
        """计算查询词覆盖率"""
        query_terms = set(self._tokenize(query.lower()))
        query_terms = query_terms - self.stopwords

        if not query_terms:
            return [0.5] * len(documents)

        scores = []
        for doc in documents:
            doc_terms = set(self._tokenize(doc.lower()))
            coverage = len(query_terms & doc_terms) / len(query_terms)
            scores.append(coverage)

        return scores

    def _compute_length_penalty(self, documents: List[str]) -> List[float]:
        """计算长度奖励（适中长度的文档得分更高）"""
        lengths = [len(doc) for doc in documents]
        avg_length = sum(lengths) / len(lengths)

        scores = []
        for length in lengths:
            # 长度接近平均值的文档得分更高
            penalty = 1 - abs(length - avg_length) / (avg_length + 1)
            scores.append(max(0.1, penalty))

        return scores

    def _tokenize(self, text: str) -> List[str]:
        """简单的文本分词"""
        # 去除标点符号，按空格分词
        text = re.sub(r"[^\w\s]", " ", text)
        return [word for word in text.split() if len(word) > 1]


def create_enhanced_rag_prompt(
    question: str, retrieved_docs: List[Tuple[str, float]], use_scores: bool = True
) -> str:
    """创建增强的RAG提示，包含文档相关性得分"""
    context_parts = []
    for i, (doc, score) in enumerate(retrieved_docs[:10]):
        if use_scores:
            # 包含相关性得分信息
            relevance = "高" if score > 0.8 else "中" if score > 0.6 else "低"
            context_parts.append(f"文档{i + 1} (相关性: {relevance}):\n{doc}\n")
        else:
            context_parts.append(f"文档{i + 1}:\n{doc}\n")

    context = "\n".join(context_parts)

    enhanced_prompt = f"""
基于以下检索到的文档，请准确回答问题。请特别注意文档的相关性评级。

问题: {question}

检索到的相关文档:
{context}

回答要求:
1. 仔细阅读所有文档，特别关注高相关性的文档
2. 基于文档内容给出准确的答案
3. 如果文档中没有足够信息，请说明
4. 将最终答案用大括号包裹，如: {{答案}}

请回答:
"""
    return enhanced_prompt


class LocalSentenceSplitter:
    def __init__(self, chunk_size, chunk_overlap) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @staticmethod
    def _zng(paragraph):
        pattern = "([！？。…!?.\n])"
        return [sent for sent in re.split(pattern, paragraph, flags=re.U)]

    @staticmethod
    def _zng_new(paragraph):
        sentence = []
        # 使用正则表达式分割句子，保留分隔符
        pattern = r"([！？。…!?.\n])"
        parts = re.split(pattern, paragraph, flags=re.U)

        current_sentence = ""
        for i, part in enumerate(parts):
            if part.strip():  # 忽略空字符串
                current_sentence += part
                # 如果是分隔符，且不是最后一个部分，结束当前句子
                if re.match(r"[！？。…!?.\n]", part) and current_sentence.strip():
                    sentence.append(current_sentence.strip())
                    current_sentence = ""

        # 添加剩余的部分
        if current_sentence.strip():
            sentence.append(current_sentence.strip())

        return sentence

    def split_text(self, segment):
        chunks, chunk_now, size_now = [], [], 0

        for s in LocalSentenceSplitter._zng_new(segment):
            # 如果当前句子加上现有块会超过chunk_size，先处理现有块
            if size_now + len(s) > self.chunk_size and chunk_now:
                # 将当前块添加到结果中
                chunks.append("".join(chunk_now))

                # 获取重叠部分
                overlap, overlap_size = self._get_overlap(chunk_now)
                chunk_now = overlap
                size_now = overlap_size

            # 添加当前句子
            chunk_now.append(s)
            size_now += len(s)

        # 处理最后一个块
        if chunk_now:
            chunks.append("".join(chunk_now))

        return chunks

    def _get_overlap(self, chunk):
        rchunk = chunk[:]
        rchunk.reverse()
        size_now, overlap = 0, []
        for s in rchunk[:-1]:
            overlap.append(s)
            size_now += len(s)
            if size_now > self.chunk_overlap:
                break
        overlap.reverse()
        return overlap, size_now


class OllamaEmbedding:
    """
    调用本地 Ollama 的 /embeddings 接口来获取文本的Embedding。
    假设 Ollama 版本支持 embeddings 功能，且在 localhost:11434 端口提供服务。
    你可以根据需要修改 URL、超时、模型名称等。
    """

    def __init__(
        self, host="http://localhost:11434", model="bge-large", work_dir="work_dir"
    ):
        self.host = host
        self.model = model
        self.work_dir = work_dir
        # 日志文件，可在此记录一些embedding的调用信息
        self.log_path = os.path.join(self.work_dir, "logs.txt")
        os.makedirs(self.work_dir, exist_ok=True)

    def _log(self, msg: str):
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        输入若干文本，返回它们的向量（shape=[len(texts), dim]）。
        使用真正的批处理和并发来提高效率。
        """
        embeddings = []
        total_texts = len(texts)

        print(f"开始处理 {total_texts} 个文本块...")
        print(f"📊 使用批处理大小: {batch_size}")

        # 使用线程池并发处理
        def get_embedding(text_batch):
            """获取单个文本的embedding"""
            try:
                # 如果Ollama支持批量处理，可以发送整个batch
                # 这里先尝试单个文本的优化版本
                batch_results = []
                for text in text_batch:
                    payload = {"model": self.model, "prompt": text}
                    url = f"{self.host}/api/embeddings"
                    r = requests.post(url, json=payload, timeout=30)  # 减少超时时间
                    r.raise_for_status()
                    data = r.json()
                    emb = data.get("embedding", [])
                    batch_results.append(emb)
                return batch_results
            except Exception as e:
                self._log(f"[encode] error for batch, error={e}")
                # 返回零向量
                return [[0.0] * 1024 for _ in text_batch]

        # 并发处理批次
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            future_to_batch = {}

            # 提交所有批次任务
            for i in range(0, total_texts, batch_size):
                batch = texts[i : i + batch_size]
                future = executor.submit(get_embedding, batch)
                future_to_batch[future] = (i, len(batch))

            # 收集结果
            completed = 0
            for future in concurrent.futures.as_completed(future_to_batch):
                batch_start, batch_len = future_to_batch[future]
                try:
                    batch_embeddings = future.result()
                    embeddings.extend(batch_embeddings)
                    completed += batch_len

                    # 进度提示
                    if completed % 100 == 0 or completed == total_texts:
                        print(
                            f"已处理: {completed}/{total_texts} ({completed / total_texts * 100:.1f}%)"
                        )

                except Exception as e:
                    print(f"警告：批次 {batch_start} 处理失败: {e}")
                    # 添加零向量替代
                    embeddings.extend([[0.0] * 1024 for _ in range(batch_len)])
                    completed += batch_len

        return np.array(embeddings)


class HNSWVectorStore:
    """
    用 hnswlib 来管理向量索引。采用 'cosine' 作为距离度量。
    """

    def __init__(self, embedding_dim: int, work_dir: str = "work_dir"):
        self.embedding_dim = embedding_dim
        self.work_dir = work_dir
        os.makedirs(self.work_dir, exist_ok=True)

        # index.bin是hnswlib的索引文件，labels.npy是文本的label
        self.index_path = os.path.join(self.work_dir, "index.bin")
        self.labels_path = os.path.join(self.work_dir, "labels.npy")

        # 判断索引文件是否已经存在，决定是加载还是新建
        if os.path.exists(self.index_path) and os.path.exists(self.labels_path):
            # 加载现有索引
            self.index = hnswlib.Index(space="cosine", dim=self.embedding_dim)
            self.index.load_index(self.index_path)
            self.labels = np.load(self.labels_path, allow_pickle=True).tolist()
            print("[HNSWVectorStore] index loaded from disk.")
        else:
            # 创建新索引
            self.index = hnswlib.Index(space="cosine", dim=self.embedding_dim)
            self.index.init_index(max_elements=100000, ef_construction=200, M=16)
            self.labels = []
            print("[HNSWVectorStore] created new empty index.")

    def add_texts(self, texts: List[str], embeddings: np.ndarray):
        """
        将文本和其向量插入 HNSW 索引，并记录 labels（即文本内容）。
        """
        num_new = embeddings.shape[0]
        start_id = len(self.labels)
        ids = np.arange(start_id, start_id + num_new)

        # 插入向量
        self.index.add_items(embeddings, ids)
        # 记录文本，以便检索时能得到对应的文本
        self.labels.extend(texts)

    def save(self):
        """
        将索引和对应 labels 保存到磁盘。
        """
        self.index.save_index(self.index_path)
        np.save(
            self.labels_path, np.array(self.labels, dtype=object), allow_pickle=True
        )
        print("[HNSWVectorStore] index saved.")

    def similarity_search(
        self, query_embedding: np.ndarray, top_k: int = 3
    ) -> List[str]:
        """
        基于向量检索最相似的 Top-K 文本。
        """
        # hnswlib 返回的是 (ids, distances)
        ids, distances = self.index.knn_query(query_embedding, k=top_k)
        # ids shape: (1, top_k)   distances shape: (1, top_k)
        # 这里假设只有一个查询向量，所以取 ids[0]
        print(ids)
        result_texts = [self.labels[idx] for idx in ids[0]]
        return result_texts


class NaiveRAG:
    """
    一个简易的RAG示例：用本地 Ollama 生成Embedding，再用HNSW检索相似文本，最后拼接回答。
    """

    def __init__(
        self, embedding_dim: int = 1024, work_dir="work_dir", model="bge-large"
    ):
        self.work_dir = work_dir
        self.embedding_model = OllamaEmbedding(
            host="http://localhost:11434", model=model, work_dir=work_dir
        )
        self.vector_store = HNSWVectorStore(
            embedding_dim=embedding_dim, work_dir=work_dir
        )

    def build_index(self, text_chunks: List[str]):
        """
        对text_chunks做embedding并插入索引，然后保存索引到磁盘。
        """
        embeddings = self.embedding_model.encode(text_chunks)  # [N, dim]
        self.vector_store.add_texts(text_chunks, embeddings)
        self.vector_store.save()

    def generate_prompt(self, query: str, top_k: int = 3) -> str:
        """
        对用户query做embedding，然后从索引中检索top_k文本块，用简单方式拼接。
        """
        query_emb = self.embedding_model.encode([query])[0]  # shape=[dim]
        retrieved_texts = self.vector_store.similarity_search(query_emb, top_k=top_k)

        # TODO：加分项添加reranker，对retrieved_texts进行rerank
        # print(retrieved_texts)
        # 这里仅用一个很简单的拼接回答示例
        context = "\n".join(retrieved_texts)
        # answer = (
        #    f"You are a helpful assistant please answer the question {query} with given context:\n{context}"
        # )
        prompt = naive_prompt + f"Q:{query}\ntexts:{context}\nA:"
        return prompt

    def generate_prompt_advanced(
        self, question, k=10, use_reranking=True, use_hybrid=False
    ):
        """
        高级RAG生成方法，支持重排序和混合搜索
        """
        # 首先进行标准检索，获取更多候选
        query_emb = self.embedding_model.encode([question])[0]
        expanded_k = k * 2  # 扩展检索
        retrieved_texts = self.vector_store.similarity_search(
            query_emb, top_k=expanded_k
        )

        if use_reranking:
            # 使用重排序
            reranker = AdvancedReranker()

            # 为检索到的文档分配初始分数（基于检索顺序）
            initial_scores = [1.0 - (i * 0.1) for i in range(len(retrieved_texts))]

            # 重排序
            reranked_docs = reranker.rerank_documents(
                question, retrieved_texts, initial_scores
            )
            docs_with_scores = reranked_docs[:k]

            # 生成增强提示
            prompt = create_enhanced_rag_prompt(
                question, docs_with_scores, use_scores=True
            )

        elif use_hybrid:
            # 简化的混合搜索：结合语义检索和关键词匹配
            reranker = AdvancedReranker()

            # 计算查询覆盖率作为额外的评分维度
            coverage_scores = reranker._compute_query_coverage(
                question, retrieved_texts
            )
            tfidf_scores = reranker._compute_tfidf_similarity(question, retrieved_texts)

            # 组合分数
            combined_scores = []
            for i in range(len(retrieved_texts)):
                semantic_score = 1.0 - (i * 0.1)  # 基于检索顺序
                combined_score = (
                    0.7 * semantic_score
                    + 0.3 * (coverage_scores[i] + tfidf_scores[i]) / 2
                )
                combined_scores.append(combined_score)

            # 按组合分数排序
            docs_with_scores = list(zip(retrieved_texts, combined_scores))
            docs_with_scores.sort(key=lambda x: x[1], reverse=True)
            docs_with_scores = docs_with_scores[:k]

            # 生成增强提示
            prompt = create_enhanced_rag_prompt(
                question, docs_with_scores, use_scores=True
            )

        else:
            # 标准检索
            docs_with_scores = [(text, 1.0) for text in retrieved_texts[:k]]
            context = "\n".join(retrieved_texts[:k])
            prompt = naive_prompt + f"Q:{question}\ntexts:{context}\nA:"

        return prompt

    def generate_prompt_with_reranking(self, question, k=10):
        """使用重排序的RAG生成方法"""
        return self.generate_prompt_advanced(
            question, k, use_reranking=True, use_hybrid=False
        )

    def generate_prompt_with_hybrid_search(self, question, k=10):
        """使用混合搜索的RAG生成方法"""
        return self.generate_prompt_advanced(
            question, k, use_reranking=False, use_hybrid=True
        )
