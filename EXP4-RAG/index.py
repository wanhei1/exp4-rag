import os
from NaiveRAG import NaiveRAG, LocalSentenceSplitter


def main():
    text_file = "./concatenated_paragraphs.txt"
    if not os.path.exists(text_file):
        print(f"未找到文件: {text_file}")
        return

    print("=== RAG索引构建开始 ===")

    # 读取文本数据
    print("1. 读取文本数据...")
    with open(text_file, "r", encoding="utf-8") as f:
        text_list = f.readlines()
    print(f"读取完成，共 {len(text_list)} 个段落")

    # 初始化文本分块器
    print("2. 初始化文本分块器...")
    splitter = LocalSentenceSplitter(chunk_size=256, chunk_overlap=64)

    # 初始化RAG系统
    print("3. 初始化RAG系统...")
    rag = NaiveRAG(embedding_dim=1024, work_dir="./work_dir", model="bge-large")

    # 文本分块
    print("4. 进行文本分块...")
    texts = []
    total_paragraphs = len(text_list)

    for i, item in enumerate(text_list):
        splitted_chunks = splitter.split_text(item.strip())
        texts.extend(splitted_chunks)

        # 进度提示
        if (i + 1) % 100 == 0 or (i + 1) == total_paragraphs:
            print(
                f"   分块进度: {i + 1}/{total_paragraphs} ({(i + 1) / total_paragraphs * 100:.1f}%)"
            )

    print(f"分块完成！共生成 {len(texts)} 个文本块")

    # 估算处理时间
    estimated_time_minutes = len(texts) * 0.15 / 60  # 每个块约150ms
    print(f"预计构建时间: {estimated_time_minutes:.1f} 分钟")

    # 构建索引
    print("5. 开始构建向量索引...")
    rag.build_index(texts)
    print("=== 索引构建完成！ ===")

    # 显示一些统计信息
    print("\n统计信息:")
    print(f"- 原始段落数: {total_paragraphs}")
    print(f"- 文本块数: {len(texts)}")
    print(f"- 平均每段落生成块数: {len(texts) / total_paragraphs:.1f}")
    print("- 索引文件保存在: ./work_dir/")


if __name__ == "__main__":
    main()
