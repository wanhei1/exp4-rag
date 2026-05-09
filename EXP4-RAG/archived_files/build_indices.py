#!/usr/bin/env python3
"""
索引预构建脚本：为所有参数组合预先构建索引
这是一次性的操作，构建完成后可以重复使用索引进行评估
"""

import os
import time
from NaiveRAG import NaiveRAG, LocalSentenceSplitter


def prebuild_all_indices():
    """预构建所有参数组合的索引"""
    print("🚀 === 索引预构建脚本 ===")
    print("📝 将为所有参数组合预先构建索引")
    print("⏱️ 这是一次性操作，完成后可重复使用")
    print()

    # 定义所有参数组合
    param_combinations = [
        (256, 64, "256/64 (基准)"),
        (256, 128, "256/128"),
        (256, 32, "256/32"),
        (512, 64, "512/64"),
        (512, 128, "512/128"),
        (128, 32, "128/32"),
        (1024, 256, "1024/256"),
    ]

    print(f"📊 将构建 {len(param_combinations)} 个不同参数组合的索引:")
    for chunk_size, chunk_overlap, label in param_combinations:
        print(f"   - {label}: chunk_size={chunk_size}, overlap={chunk_overlap}")
    print()

    # 读取原始文本（只读一次）
    print("📚 读取原始知识库...")
    with open("./concatenated_paragraphs.txt", "r", encoding="utf-8") as f:
        text_list = f.readlines()
    print(f"✅ 读取完成，共{len(text_list)}个段落")
    print()

    # 构建每个索引
    total_start_time = time.time()

    for i, (chunk_size, chunk_overlap, label) in enumerate(param_combinations, 1):
        print(f"🏗️ [{i}/{len(param_combinations)}] 构建索引: {label}")

        work_dir = f"./index_{chunk_size}_{chunk_overlap}"

        # 检查是否已存在索引
        if os.path.exists(f"{work_dir}/index.bin"):
            print("   ✅ 索引已存在，跳过构建")
            print()
            continue

        index_start_time = time.time()

        try:
            # 第一步：分块
            print(
                f"   📝 步骤1/2: 分块处理 (chunk_size={chunk_size}, overlap={chunk_overlap})"
            )
            splitter = LocalSentenceSplitter(
                chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )
            texts = []
            chunk_count = 0

            for j, item in enumerate(text_list):
                chunks = splitter.split_text(item.strip())
                texts.extend(chunks)
                chunk_count += len(chunks)

                # 进度提示
                if (j + 1) % 200 == 0 or (j + 1) == len(text_list):
                    print(
                        f"      处理进度: {j + 1}/{len(text_list)} ({(j + 1) / len(text_list) * 100:.1f}%)"
                    )

            print(f"   📊 分块完成：{len(text_list)} 段落 → {len(texts)} 文本块")

            # 第二步：构建向量索引
            print("   🔨 步骤2/2: 构建向量索引...")

            # 创建工作目录
            os.makedirs(work_dir, exist_ok=True)

            rag = NaiveRAG(embedding_dim=1024, work_dir=work_dir, model="bge-large")
            rag.build_index(texts)

            index_time = time.time() - index_start_time
            print(f"   ✅ 索引构建完成！耗时: {index_time:.1f}秒")
            print(f"   💾 索引保存位置: {work_dir}")

            # 验证索引文件
            index_files = ["index.bin", "labels.npy"]
            for file in index_files:
                if os.path.exists(f"{work_dir}/{file}"):
                    size = os.path.getsize(f"{work_dir}/{file}") / (1024 * 1024)  # MB
                    print(f"      📄 {file}: {size:.1f} MB")
                else:
                    print(f"      ❌ 缺失文件: {file}")

        except Exception as e:
            print(f"   ❌ 索引构建失败: {e}")

        print()

    total_time = time.time() - total_start_time
    print("🎉 === 所有索引构建完成！===")
    print(f"⏱️ 总耗时: {total_time:.1f}秒 ({total_time / 60:.1f}分钟)")
    print()

    # 显示构建结果总结
    print("📊 构建结果总结:")
    successful_indices = 0

    for chunk_size, chunk_overlap, label in param_combinations:
        work_dir = f"./index_{chunk_size}_{chunk_overlap}"
        if os.path.exists(f"{work_dir}/index.bin"):
            successful_indices += 1
            print(f"   ✅ {label}: {work_dir}")
        else:
            print(f"   ❌ {label}: 构建失败")

    print(f"\n🏆 成功构建: {successful_indices}/{len(param_combinations)} 个索引")

    if successful_indices == len(param_combinations):
        print("\n✨ 所有索引构建成功！现在可以运行快速评估脚本了")
        print("💡 下一步运行: uv run python fast_evaluation.py 50")
    else:
        print(
            f"\n⚠️ 有 {len(param_combinations) - successful_indices} 个索引构建失败，请检查错误信息"
        )


def list_existing_indices():
    """列出已存在的索引"""
    print("📋 === 现有索引检查 ===")

    param_combinations = [
        (256, 64, "256/64 (基准)"),
        (256, 128, "256/128"),
        (256, 32, "256/32"),
        (512, 64, "512/64"),
        (512, 128, "512/128"),
        (128, 32, "128/32"),
        (1024, 256, "1024/256"),
    ]

    existing_count = 0

    for chunk_size, chunk_overlap, label in param_combinations:
        work_dir = f"./index_{chunk_size}_{chunk_overlap}"
        if os.path.exists(f"{work_dir}/index.bin"):
            existing_count += 1

            # 获取文件大小
            index_size = os.path.getsize(f"{work_dir}/index.bin") / (1024 * 1024)
            labels_size = 0
            if os.path.exists(f"{work_dir}/labels.npy"):
                labels_size = os.path.getsize(f"{work_dir}/labels.npy") / (1024 * 1024)

            print(
                f"   ✅ {label}: {work_dir} (索引: {index_size:.1f}MB, 标签: {labels_size:.1f}MB)"
            )
        else:
            print(f"   ❌ {label}: 不存在")

    print(f"\n📊 总计: {existing_count}/{len(param_combinations)} 个索引已存在")

    if existing_count == len(param_combinations):
        print("🎉 所有索引都已存在，可以直接运行评估！")
    elif existing_count > 0:
        print("💡 部分索引已存在，可以选择只构建缺失的索引")
    else:
        print("🔧 没有现有索引，需要全新构建")


def main():
    """主函数"""
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "check":
        # 只检查现有索引
        list_existing_indices()
    else:
        # 构建索引
        print("🔍 首先检查现有索引...")
        list_existing_indices()
        print()

        response = input("是否继续构建缺失的索引？(y/N): ")
        if response.lower() == "y":
            prebuild_all_indices()
        else:
            print("已取消索引构建")


if __name__ == "__main__":
    main()
