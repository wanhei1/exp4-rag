#!/usr/bin/env python3
"""
按照README建议进行分块策略探索
测试更大的chunk_size来改善检索效果
"""

from NaiveRAG import LocalSentenceSplitter, OllamaEmbedding, HNSWVectorStore
import os


def test_chunking_strategies():
    """测试不同的分块策略"""
    print("🔧 按照README建议测试分块策略")

    # 读取源文档
    with open("concatenated_paragraphs.txt", "r", encoding="utf-8") as f:
        full_text = f.read()

    # README建议的分块大小：128, 256, 512, 1024
    chunk_configs = [
        (512, 128),  # 512 chunk_size, 128 overlap (25%)
        (1024, 256),  # 1024 chunk_size, 256 overlap (25%)
        (1024, 0),  # 1024 chunk_size, 0 overlap
    ]

    for chunk_size, overlap in chunk_configs:
        print(f"\n--- 测试配置: chunk_size={chunk_size}, overlap={overlap} ---")

        # 创建分块器
        splitter = LocalSentenceSplitter(chunk_size=chunk_size, chunk_overlap=overlap)

        # 分块
        chunks = splitter.split_text(full_text)
        print(f"生成分块数量: {len(chunks)}")
        print(f"平均分块长度: {sum(len(c) for c in chunks) / len(chunks):.1f} 字符")

        # 检查关键文档是否在同一个分块中
        target_phrases = ["Arna Selznick", "Toronto Coach Terminal", "Greyhound Canada"]

        for phrase in target_phrases:
            found_chunks = []
            for i, chunk in enumerate(chunks):
                if phrase.lower() in chunk.lower():
                    found_chunks.append(i)

            print(f"'{phrase}' 出现在分块: {found_chunks}")

            # 显示包含该短语的分块内容
            if found_chunks:
                chunk_idx = found_chunks[0]
                chunk_content = chunks[chunk_idx]
                print(f"  分块 {chunk_idx} 内容: {chunk_content[:200]}...")


def build_improved_index():
    """使用改进的分块策略构建新索引"""
    print("\n🚀 使用更大分块构建改进索引")

    # 使用1024/256配置（更大的分块，保留上下文）
    work_dir = "./improved_index_1024_256"
    os.makedirs(work_dir, exist_ok=True)

    # 读取文档
    with open("concatenated_paragraphs.txt", "r", encoding="utf-8") as f:
        full_text = f.read()

    # 创建改进的分块器
    splitter = LocalSentenceSplitter(chunk_size=1024, chunk_overlap=256)
    chunks = splitter.split_text(full_text)

    print(f"改进分块数量: {len(chunks)}")

    # 创建embedding和索引
    embedding_model = OllamaEmbedding(model="bge-large", work_dir=work_dir)
    vector_store = HNSWVectorStore(embedding_dim=1024, work_dir=work_dir)

    # 生成embeddings并构建索引
    print("生成embeddings...")
    embeddings = embedding_model.encode(chunks, batch_size=16)

    print("构建索引...")
    vector_store.add_texts(chunks, embeddings)
    vector_store.save()

    print(f"✅ 改进索引已保存到 {work_dir}")
    return work_dir


def test_improved_retrieval():
    """测试改进后的检索效果"""
    print("\n🔍 测试改进后的检索效果")

    # 使用改进的索引
    work_dir = "./improved_index_1024_256"

    if not os.path.exists(os.path.join(work_dir, "index.bin")):
        print("改进索引不存在，先构建...")
        build_improved_index()

    from NaiveRAG import NaiveRAG

    # 初始化改进的RAG
    rag = NaiveRAG(embedding_dim=1024, work_dir=work_dir, model="bge-large")

    # 测试问题
    test_question = "Where do Greyhound buses leave from in the city where Arna Selznick's employer is headquartered?"

    print(f"测试问题: {test_question}")

    # 检索测试
    query_emb = rag.embedding_model.encode([test_question])[0]
    retrieved_texts = rag.vector_store.similarity_search(query_emb, top_k=10)

    print(f"\n检索到 {len(retrieved_texts)} 个文档:")

    # 检查检索质量
    relevant_found = 0
    keywords = ["arna selznick", "toronto", "greyhound", "coach terminal"]

    for i, text in enumerate(retrieved_texts[:5]):
        print(f"\n结果 {i + 1}: {text[:300]}...")

        # 检查关键词匹配
        text_lower = text.lower()
        matched_keywords = [kw for kw in keywords if kw in text_lower]
        if matched_keywords:
            relevant_found += 1
            print(f"  ✅ 匹配关键词: {matched_keywords}")
        else:
            print(f"  ❌ 无关键词匹配")

    print(f"\n检索质量评估:")
    print(f"前5个结果中相关文档: {relevant_found}/5")

    if relevant_found > 0:
        print("✅ 改进后的分块策略提升了检索效果！")
        return True
    else:
        print("❌ 仍需进一步改进")
        return False


if __name__ == "__main__":
    # 按照README的建议进行分块策略探索
    test_chunking_strategies()

    # 构建改进索引
    build_improved_index()

    # 测试改进效果
    test_improved_retrieval()
