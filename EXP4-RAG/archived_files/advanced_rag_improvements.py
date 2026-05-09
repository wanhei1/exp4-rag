#!/usr/bin/env python3
"""
高级RAG改进：重排序器、多向量检索和混合搜索
"""

import re
import math
from typing import List, Tuple, Dict
from collections import Counter
import numpy as np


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
        """
        使用多种策略对检索到的文档进行重排序
        """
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
        # 简化的TF-IDF实现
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


class MultiVectorRetriever:
    """多向量检索器"""

    def __init__(self, vector_store, reranker=None):
        self.vector_store = vector_store
        self.reranker = reranker or AdvancedReranker()

    def retrieve_with_expansion(
        self, query: str, k: int = 10, expansion_factor: int = 2
    ) -> List[Tuple[str, float]]:
        """
        扩展检索：先检索更多候选，然后重排序
        """
        # 第一阶段：检索更多候选文档
        expanded_k = k * expansion_factor

        # 使用embedding获取查询向量
        from llm_client import run_llm

        # 这里需要使用embedding模型，暂时简化处理
        query_emb = (
            self.vector_store.embedding_model.encode([query])[0]
            if hasattr(self.vector_store, "embedding_model")
            else None
        )

        if query_emb is not None:
            # 使用similarity_search方法
            retrieved_texts = self.vector_store.similarity_search(
                query_emb, top_k=expanded_k
            )
            candidate_docs = retrieved_texts
            # 为简化，给所有文档相同的初始分数
            candidate_scores = [1.0] * len(candidate_docs)
        else:
            # 降级到标准检索
            candidate_docs = []
            candidate_scores = []

        # 第二阶段：重排序
        if candidate_docs:
            reranked_docs = self.reranker.rerank_documents(
                query, candidate_docs, candidate_scores
            )
        else:
            reranked_docs = []

        # 返回前k个结果
        return reranked_docs[:k]

    def retrieve_with_query_decomposition(
        self, query: str, k: int = 10
    ) -> List[Tuple[str, float]]:
        """
        查询分解：将复杂问题分解为多个子问题
        """
        # 简单的查询分解策略
        sub_queries = self._decompose_query(query)

        all_results = {}

        # 对每个子查询进行检索
        for sub_query in sub_queries:
            indices, scores = self.vector_store.search(sub_query, k)

            for idx, score in zip(indices[0], scores[0]):
                if idx < len(self.vector_store.labels):
                    doc = self.vector_store.labels[idx]
                    if doc in all_results:
                        all_results[doc] = max(all_results[doc], score)
                    else:
                        all_results[doc] = score

        # 按得分排序并返回
        sorted_results = sorted(all_results.items(), key=lambda x: x[1], reverse=True)
        return sorted_results[:k]

    def _decompose_query(self, query: str) -> List[str]:
        """简单的查询分解"""
        sub_queries = [query]  # 总是包含原查询

        # 如果查询包含"and"，则分解
        if " and " in query.lower():
            parts = query.lower().split(" and ")
            sub_queries.extend([part.strip() for part in parts])

        # 如果查询是疑问句，尝试提取关键概念
        question_words = ["what", "who", "where", "when", "how", "why", "which"]
        for qword in question_words:
            if query.lower().startswith(qword):
                # 提取问题的核心部分
                core = query[len(qword) :].strip()
                if core:
                    sub_queries.append(core)
                break

        return list(set(sub_queries))  # 去重


class HybridSearcher:
    """混合搜索：结合密集和稀疏检索"""

    def __init__(self, vector_store):
        self.vector_store = vector_store
        self.reranker = AdvancedReranker()

    def hybrid_search(
        self, query: str, k: int = 10, alpha: float = 0.7
    ) -> List[Tuple[str, float]]:
        """
        混合搜索：alpha * 密集检索 + (1-alpha) * 稀疏检索
        """
        # 密集检索（向量相似度）
        dense_indices, dense_scores = self.vector_store.search(query, k * 2)
        dense_results = {}

        for idx, score in zip(dense_indices[0], dense_scores[0]):
            if idx < len(self.vector_store.labels):
                doc = self.vector_store.labels[idx]
                dense_results[doc] = score

        # 稀疏检索（BM25风格的词汇匹配）
        sparse_results = self._bm25_search(query, k * 2)

        # 组合得分
        all_docs = set(dense_results.keys()) | set(sparse_results.keys())
        hybrid_results = {}

        for doc in all_docs:
            dense_score = dense_results.get(doc, 0)
            sparse_score = sparse_results.get(doc, 0)
            hybrid_score = alpha * dense_score + (1 - alpha) * sparse_score
            hybrid_results[doc] = hybrid_score

        # 排序并返回
        sorted_results = sorted(
            hybrid_results.items(), key=lambda x: x[1], reverse=True
        )
        return sorted_results[:k]

    def _bm25_search(self, query: str, k: int) -> Dict[str, float]:
        """简化的BM25搜索"""
        query_terms = self.reranker._tokenize(query.lower())
        query_terms = [t for t in query_terms if t not in self.reranker.stopwords]

        if not query_terms:
            return {}

        doc_scores = {}
        total_docs = len(self.vector_store.labels)

        # 计算每个文档的BM25得分
        for i, doc in enumerate(self.vector_store.labels):
            if not doc:
                continue

            doc_terms = self.reranker._tokenize(doc.lower())
            doc_length = len(doc_terms)

            score = 0
            for term in query_terms:
                term_freq = doc_terms.count(term)
                if term_freq > 0:
                    # 简化的BM25公式
                    idf = math.log(
                        total_docs
                        / (
                            sum(
                                1 for d in self.vector_store.labels if term in d.lower()
                            )
                            + 1
                        )
                    )
                    tf_component = (term_freq * 2.0) / (
                        term_freq + 1.2 * (0.25 + 0.75 * doc_length / 100)
                    )
                    score += idf * tf_component

            if score > 0:
                doc_scores[doc] = score

        # 归一化分数
        if doc_scores:
            max_score = max(doc_scores.values())
            for doc in doc_scores:
                doc_scores[doc] /= max_score

        return doc_scores


def create_enhanced_rag_prompt(
    question: str, retrieved_docs: List[Tuple[str, float]], use_scores: bool = True
) -> str:
    """
    创建增强的RAG提示，包含文档相关性得分
    """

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


# 在NaiveRAG类中集成这些改进
def enhance_naive_rag():
    """为NaiveRAG添加高级功能的示例"""

    print("🚀 === 高级RAG功能演示 ===")

    # 这里可以添加集成代码
    # 例如在NaiveRAG.generate_prompt()方法中使用这些高级功能

    example_usage = """
    # 使用示例：
    
    # 1. 在NaiveRAG类中添加重排序功能
    def generate_prompt_with_reranking(self, question, k=10):
        # 扩展检索
        retriever = MultiVectorRetriever(self.vector_store)
        docs_with_scores = retriever.retrieve_with_expansion(question, k)
        
        # 生成增强提示
        prompt = create_enhanced_rag_prompt(question, docs_with_scores)
        return prompt
    
    # 2. 使用混合搜索
    def generate_prompt_with_hybrid_search(self, question, k=10):
        hybrid_searcher = HybridSearcher(self.vector_store)
        docs_with_scores = hybrid_searcher.hybrid_search(question, k)
        
        prompt = create_enhanced_rag_prompt(question, docs_with_scores)
        return prompt
    """

    print(example_usage)


if __name__ == "__main__":
    enhance_naive_rag()
