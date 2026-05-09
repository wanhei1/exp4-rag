#!/usr/bin/env python3
"""
简单的关键词检索验证
"""

import re
from NaiveRAG import NaiveRAG


def keyword_search_test():
    """用关键词搜索验证数据存在性"""
    print("🔍 关键词搜索验证")

    # 读取所有文档
    with open("concatenated_paragraphs.txt", "r", encoding="utf-8") as f:
        all_lines = f.readlines()

    all_lines = [line.strip() for line in all_lines if line.strip()]
    print(f"总文档数: {len(all_lines)}")

    # 测试问题
    question = "Where do Greyhound buses leave from in the city where Arna Selznick's employer is headquartered?"

    # 关键词搜索
    keywords = [
        "Arna Selznick",
        "Greyhound",
        "Toronto",
        "bus terminal",
        "Coach Terminal",
    ]

    print(f"\n问题: {question}")
    print(f"关键词: {keywords}")

    for keyword in keywords:
        print(f"\n--- 搜索关键词: {keyword} ---")
        matches = []
        for i, line in enumerate(all_lines):
            if keyword.lower() in line.lower():
                matches.append((i, line))

        print(f"找到 {len(matches)} 个匹配")
        for i, (line_num, content) in enumerate(matches[:3]):  # 只显示前3个
            print(f"  {i + 1}. 行{line_num}: {content[:200]}...")


def vector_search_vs_keyword():
    """对比向量搜索和关键词搜索"""
    print("\n🔍 向量搜索 vs 关键词搜索对比")

    # 初始化RAG
    work_dir = "./simple_batch_index_256_64"
    rag = NaiveRAG(embedding_dim=1024, work_dir=work_dir, model="bge-large")

    question = "Where do Greyhound buses leave from in the city where Arna Selznick's employer is headquartered?"

    # 向量搜索
    print("\n=== 向量搜索结果 ===")
    query_emb = rag.embedding_model.encode([question])[0]
    vector_results = rag.vector_store.similarity_search(query_emb, top_k=10)

    for i, text in enumerate(vector_results[:5]):
        print(f"向量结果 {i + 1}: {text[:150]}...")

    # 简单关键词搜索
    print("\n=== 关键词搜索结果 ===")
    with open("concatenated_paragraphs.txt", "r", encoding="utf-8") as f:
        all_lines = f.readlines()

    all_lines = [line.strip() for line in all_lines if line.strip()]

    # 搜索相关关键词
    keywords = ["arna selznick", "greyhound", "toronto coach", "bus terminal"]
    keyword_results = []

    for line in all_lines:
        line_lower = line.lower()
        score = 0
        for keyword in keywords:
            if keyword in line_lower:
                score += 1
        if score > 0:
            keyword_results.append((score, line))

    # 按得分排序
    keyword_results.sort(key=lambda x: x[0], reverse=True)

    print(f"关键词搜索找到 {len(keyword_results)} 个相关文档")
    for i, (score, text) in enumerate(keyword_results[:5]):
        print(f"关键词结果 {i + 1} (得分: {score}): {text[:150]}...")

    # 分析重叠度
    print("\n=== 重叠分析 ===")
    vector_set = set(text[:100] for text in vector_results[:10])  # 用前100字符作为标识
    keyword_set = set(text[:100] for _, text in keyword_results[:10])

    overlap = vector_set & keyword_set
    print(f"向量搜索前10结果: {len(vector_set)}")
    print(f"关键词搜索前10结果: {len(keyword_set)}")
    print(f"重叠结果: {len(overlap)}")

    if len(overlap) == 0:
        print("⚠️ 向量搜索和关键词搜索结果完全不重叠！这表明向量检索效果很差。")


if __name__ == "__main__":
    keyword_search_test()
    vector_search_vs_keyword()
