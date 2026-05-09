#!/usr/bin/env python3
"""
GPU加速的索引构建脚本：使用GPU加速embedding计算
与现有NaiveRAG兼容，使用hnswlib
"""

import os
import time
import torch
from sentence_transformers import SentenceTransformer
from NaiveRAG import LocalSentenceSplitter
import numpy as np
import hnswlib  # 使用hnswlib而不是faiss，保持与项目一致


class GPUAcceleratedIndexBuilder:
    """GPU加速的索引构建器"""

    def __init__(self):
        # 检查GPU可用性
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"🚀 使用设备: {self.device}")

        if self.device == "cuda":
            print(f"📊 GPU信息: {torch.cuda.get_device_name()}")
            print(
                f"💾 GPU显存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB"
            )

        # 加载embedding模型到GPU
        print("📚 加载embedding模型...")
        self.model = SentenceTransformer("BAAI/bge-large-zh-v1.5", device=self.device)
        print("✅ 模型加载完成")

    def build_single_index(self, chunk_size: int, chunk_overlap: int, label: str):
        """构建单个参数组合的索引"""
        print(f"\n🏗️ 构建索引: {label}")
        start_time = time.time()

        work_dir = f"./gpu_index_{chunk_size}_{chunk_overlap}"
        os.makedirs(work_dir, exist_ok=True)

        # 检查是否已存在
        if os.path.exists(f"{work_dir}/index.bin"):
            print("   ✅ 索引已存在，跳过构建")
            return work_dir

        # 读取并分块
        print("   📝 读取并分块文本...")
        with open("./concatenated_paragraphs.txt", "r", encoding="utf-8") as f:
            text_list = f.readlines()

        splitter = LocalSentenceSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        texts = []
        for item in text_list:
            chunks = splitter.split_text(item.strip())
            texts.extend(chunks)

        print(f"   📊 生成{len(texts)}个文本块")

        # GPU批量计算embeddings
        print("   🚀 GPU批量计算embeddings...")
        batch_size = 32  # 根据显存调整
        embeddings = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            batch_embeddings = self.model.encode(
                batch_texts, convert_to_tensor=True, show_progress_bar=False
            )
            # 转为CPU numpy数组
            embeddings.append(batch_embeddings.cpu().numpy())

            # 进度显示
            if (i + batch_size) % (batch_size * 10) == 0 or (i + batch_size) >= len(
                texts
            ):
                progress = min(i + batch_size, len(texts))
                print(
                    f"      进度: {progress}/{len(texts)} ({progress / len(texts) * 100:.1f}%)"
                )

        # 合并所有embeddings
        all_embeddings = np.vstack(embeddings)
        print(f"   📐 Embeddings形状: {all_embeddings.shape}")

        # 构建HNSW索引（使用hnswlib与项目保持一致）
        print("   🔨 构建HNSW索引...")
        dimension = all_embeddings.shape[1]

        # 使用hnswlib构建索引
        index = hnswlib.Index(space="cosine", dim=dimension)
        index.init_index(max_elements=len(texts), ef_construction=200, M=16)

        # 添加向量到索引
        ids = np.arange(len(texts))
        index.add_items(all_embeddings.astype(np.float32), ids)

        # 设置查询参数
        index.set_ef(50)

        # 保存索引和标签
        index.save_index(f"{work_dir}/index.bin")
        np.save(f"{work_dir}/labels.npy", texts)

        elapsed = time.time() - start_time
        print(f"   ✅ 索引构建完成！耗时: {elapsed:.1f}秒")
        print(f"   💾 保存位置: {work_dir}")

        return work_dir

    def build_all_indices(self):
        """构建所有参数组合的索引"""
        print("🚀 === GPU加速索引构建 ===")

        param_combinations = [
            (256, 64, "256/64 (基准)"),
            (256, 128, "256/128"),
            (256, 32, "256/32"),
            (512, 64, "512/64"),
            (512, 128, "512/128"),
            (128, 32, "128/32"),
            (1024, 256, "1024/256"),
        ]

        total_start = time.time()
        successful = 0

        for i, (chunk_size, chunk_overlap, label) in enumerate(param_combinations, 1):
            print(f"\n📊 [{i}/{len(param_combinations)}] 处理: {label}")
            try:
                self.build_single_index(chunk_size, chunk_overlap, label)
                successful += 1
            except Exception as e:
                print(f"   ❌ 构建失败: {e}")

        total_time = time.time() - total_start
        print(f"\n🎉 === 构建完成 ===")
        print(f"⏱️ 总耗时: {total_time:.1f}秒 ({total_time / 60:.1f}分钟)")
        print(f"✅ 成功构建: {successful}/{len(param_combinations)} 个索引")

        if successful == len(param_combinations):
            print("\n🚀 所有索引构建成功！现在可以运行快速评估了:")
            print("💡 运行: uv run python gpu_fast_evaluation.py 50")


def check_requirements():
    """检查依赖"""
    try:
        import torch
        import sentence_transformers
        import hnswlib

        print("✅ 所有依赖已安装")
        return True
    except ImportError as e:
        print(f"❌ 缺少依赖: {e}")
        print("📦 请安装依赖:")
        print("   uv add torch sentence-transformers")
        print("   注：hnswlib已在项目中配置")
        return False


def main():
    """主函数"""
    print("🔍 检查依赖...")
    if not check_requirements():
        return

    print("\n🚀 开始GPU加速索引构建...")
    builder = GPUAcceleratedIndexBuilder()
    builder.build_all_indices()


if __name__ == "__main__":
    main()
