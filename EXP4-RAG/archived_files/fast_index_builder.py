#!/usr/bin/env python3
"""
快速索引构建器：使用多种优化策略加速向量索引构建
支持GPU加速、并发处理、内存优化
"""

import os
import sys
import time
import numpy as np
from typing import List, Optional
from NaiveRAG import LocalSentenceSplitter
import hnswlib


class FastIndexBuilder:
    """快速索引构建器"""

    def __init__(self, use_gpu: bool = True):
        self.use_gpu = use_gpu and self._check_gpu_available()
        self.embedding_model = None
        self._init_embedding_model()

    def _check_gpu_available(self) -> bool:
        """检查GPU可用性"""
        try:
            import torch

            return torch.cuda.is_available()
        except ImportError:
            return False

    def _init_embedding_model(self):
        """初始化embedding模型"""
        if self.use_gpu:
            try:
                import torch
                from sentence_transformers import SentenceTransformer

                device = "cuda" if torch.cuda.is_available() else "cpu"
                print(f"🚀 使用GPU加速，设备: {device}")
                if device == "cuda":
                    print(f"📊 GPU: {torch.cuda.get_device_name()}")

                self.embedding_model = SentenceTransformer(
                    "BAAI/bge-large-zh-v1.5", device=device
                )
                print("✅ GPU模型加载完成")
                return
            except ImportError:
                print("⚠️ GPU依赖未安装，回退到Ollama模式")

        # 回退到Ollama
        print("🔄 使用Ollama embedding模式")
        from NaiveRAG import OllamaEmbedding

        self.embedding_model = OllamaEmbedding()

    def compute_embeddings_gpu(
        self, texts: List[str], batch_size: int = 64
    ) -> np.ndarray:
        """GPU批量计算embeddings"""
        print(f"🚀 GPU批量计算{len(texts)}个embeddings...")

        embeddings = []
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]

            # GPU批量处理
            batch_embeddings = self.embedding_model.encode(
                batch_texts,
                convert_to_tensor=True,
                show_progress_bar=False,
                normalize_embeddings=True,
            )

            # 转为numpy并添加到结果
            embeddings.append(batch_embeddings.cpu().numpy())

            # 进度显示
            progress = min(i + batch_size, len(texts))
            if progress % (batch_size * 5) == 0 or progress == len(texts):
                print(
                    f"   进度: {progress}/{len(texts)} ({progress / len(texts) * 100:.1f}%)"
                )

        return np.vstack(embeddings)

    def compute_embeddings_ollama(self, texts: List[str]) -> np.ndarray:
        """优化的Ollama embedding计算"""
        return self.embedding_model.encode(texts)

    def build_index_fast(
        self,
        chunk_size: int,
        chunk_overlap: int,
        label: str,
        texts: Optional[List[str]] = None,
    ) -> str:
        """快速构建单个索引"""
        start_time = time.time()
        work_dir = f"./fast_index_{chunk_size}_{chunk_overlap}"

        print(f"\n🏗️ 快速构建索引: {label}")
        print(f"📁 目录: {work_dir}")

        # 检查是否已存在
        if os.path.exists(f"{work_dir}/index.bin") and os.path.exists(
            f"{work_dir}/labels.npy"
        ):
            print("   ✅ 索引已存在，跳过构建")
            return work_dir

        os.makedirs(work_dir, exist_ok=True)

        if texts is None:
            # 读取和分块
            print("   📝 读取并分块文本...")
            with open("./concatenated_paragraphs.txt", "r", encoding="utf-8") as f:
                text_list = f.readlines()

            splitter = LocalSentenceSplitter(
                chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )
            texts = []
            for item in text_list:
                if item.strip():
                    chunks = splitter.split_text(item.strip())
                    texts.extend(chunks)

        print(f"   📊 处理{len(texts)}个文本块")

        # 计算embeddings
        if self.use_gpu:
            embeddings = self.compute_embeddings_gpu(texts)
        else:
            embeddings = self.compute_embeddings_ollama(texts)

        print(f"   📐 Embeddings形状: {embeddings.shape}")

        # 构建HNSW索引
        print("   🔨 构建HNSW索引...")
        dimension = embeddings.shape[1]

        index = hnswlib.Index(space="cosine", dim=dimension)
        index.init_index(max_elements=len(texts), ef_construction=200, M=16)

        # 批量添加向量
        ids = np.arange(len(texts))
        index.add_items(embeddings.astype(np.float32), ids)
        index.set_ef(50)

        # 保存
        index.save_index(f"{work_dir}/index.bin")
        np.save(f"{work_dir}/labels.npy", np.array(texts, dtype=object))

        elapsed = time.time() - start_time
        print(f"   ✅ 构建完成！耗时: {elapsed:.1f}秒")

        return work_dir

    def build_all_indices(self, param_combinations: Optional[List] = None):
        """构建所有参数组合的索引"""
        print("🚀 === 快速索引构建 ===")

        if param_combinations is None:
            param_combinations = [
                (256, 64, "256/64 (基准)"),
                (256, 128, "256/128"),
                (256, 32, "256/32"),
                (512, 64, "512/64"),
                (512, 128, "512/128"),
                (128, 32, "128/32"),
                (1024, 256, "1024/256"),
            ]

        # 预先读取和分块（避免重复IO）
        print("📖 预处理文本数据...")
        with open("./concatenated_paragraphs.txt", "r", encoding="utf-8") as f:
            text_list = [line.strip() for line in f if line.strip()]

        total_start = time.time()
        successful = 0

        for i, (chunk_size, chunk_overlap, label) in enumerate(param_combinations, 1):
            print(f"\n📊 [{i}/{len(param_combinations)}] 处理: {label}")

            try:
                # 为每个参数组合分块
                splitter = LocalSentenceSplitter(
                    chunk_size=chunk_size, chunk_overlap=chunk_overlap
                )
                texts = []
                for item in text_list:
                    chunks = splitter.split_text(item)
                    texts.extend(chunks)

                # 构建索引
                self.build_index_fast(chunk_size, chunk_overlap, label, texts)
                successful += 1

            except Exception as e:
                print(f"   ❌ 构建失败: {e}")
                import traceback

                traceback.print_exc()

        total_time = time.time() - total_start
        print(f"\n🎉 === 构建完成 ===")
        print(f"⏱️ 总耗时: {total_time:.1f}秒 ({total_time / 60:.1f}分钟)")
        print(f"✅ 成功: {successful}/{len(param_combinations)} 个索引")

        if successful == len(param_combinations):
            print("\n🚀 现在可以运行快速评估:")
            print("   python fast_parameter_comparison.py 50")


def check_dependencies():
    """检查依赖"""
    missing = []

    try:
        import torch
        import sentence_transformers

        print("✅ GPU依赖可用")
    except ImportError:
        missing.append("GPU依赖 (torch, sentence-transformers)")

    try:
        import hnswlib

        print("✅ hnswlib可用")
    except ImportError:
        missing.append("hnswlib")

    if missing:
        print(f"⚠️ 缺少依赖: {', '.join(missing)}")
        print("📦 安装建议:")
        print("   uv add torch sentence-transformers")
        return False

    return True


def main():
    """主函数"""
    print("🔍 检查依赖...")
    has_deps = check_dependencies()

    # 选择模式
    use_gpu = has_deps and input("\n🚀 是否使用GPU加速? (y/n, 默认y): ").lower() != "n"

    print(f"\n⚡ 启动快速索引构建器 (GPU: {use_gpu})")
    builder = FastIndexBuilder(use_gpu=use_gpu)

    # 可选择构建特定参数或全部
    if len(sys.argv) > 1:
        if sys.argv[1] == "single":
            # 构建单个索引进行测试
            chunk_size = int(sys.argv[2]) if len(sys.argv) > 2 else 256
            chunk_overlap = int(sys.argv[3]) if len(sys.argv) > 3 else 64
            builder.build_index_fast(
                chunk_size, chunk_overlap, f"{chunk_size}/{chunk_overlap}"
            )
        else:
            print("📖 用法:")
            print("   python fast_index_builder.py              # 构建所有索引")
            print("   python fast_index_builder.py single 256 64  # 构建单个索引")
    else:
        builder.build_all_indices()


if __name__ == "__main__":
    main()
