#!/usr/bin/env python3
import os
import json
import argparse
import numpy as np
from pymilvus import (
    connections, utility, Collection, CollectionSchema,
    FieldSchema, DataType
)


def scan_all_vector_folders(root_dir):
    """
    Quét tất cả thư mục con dạng .../<video_id>/vectors
    và trả về list path của folder vectors.
    """
    result = []
    for dirpath, dirnames, filenames in os.walk(root_dir):
        if os.path.basename(dirpath) == "vectors":
            result.append(dirpath)
    return result


def load_embedding_and_meta(vectors_dir):
    """
    Load vec.npy + meta.json từ 1 folder vectors.
    """
    # tìm file npy và json (tên có thể khác)
    npy_file = None
    json_file = None

    for f in os.listdir(vectors_dir):
        if f.endswith(".npy"):
            npy_file = os.path.join(vectors_dir, f)
        elif f.endswith(".json"):
            json_file = os.path.join(vectors_dir, f)

    if npy_file is None:
        raise FileNotFoundError(f"Không thấy file .npy trong {vectors_dir}")
    if json_file is None:
        raise FileNotFoundError(f"Không thấy file .json trong {vectors_dir}")

    vectors = np.load(npy_file)

    with open(json_file, "r", encoding="utf-8") as f:
        meta = json.load(f)

    if len(meta) != len(vectors):
        raise ValueError(f"Metadata và vectors không khớp trong {vectors_dir}")

    ids = [m["id"] for m in meta]
    filepaths = [m["filepath"] for m in meta]
    video_ids = [m["video_id"] for m in meta]
    frame_ids = [m["frame_id"] for m in meta]

    return ids, vectors, filepaths, video_ids, frame_ids


def create_collection(collection_name, dim):
    id_field = FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=False)
    vector_field = FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dim)
    filepath_field = FieldSchema(name="filepath", dtype=DataType.VARCHAR, max_length=500)
    video_field = FieldSchema(name="video_id", dtype=DataType.VARCHAR, max_length=100)
    frame_field = FieldSchema(name="frame_id", dtype=DataType.INT64)

    schema = CollectionSchema(
        fields=[id_field, vector_field, filepath_field, video_field, frame_field],
        description="Index keyframes embedding"
    )

    if utility.has_collection(collection_name):
        utility.drop_collection(collection_name)

    return Collection(collection_name, schema)


def main(args):
    # 1. Kết nối Milvus
    connections.connect("default", host=args.host, port=args.port)

    # 2. Quét toàn bộ vectors folder
    vector_folders = scan_all_vector_folders(args.vectors_dir)
    if len(vector_folders) == 0:
        raise RuntimeError("Không tìm thấy folder vectors nào!")

    print(f"Found {len(vector_folders)} folders.")

    all_ids = []
    all_vectors = []
    all_filepaths = []
    all_video_ids = []
    all_frame_ids = []

    # 3. Load toàn bộ dataset
    for folder in vector_folders:
        print(f"Loading: {folder}")
        ids, vectors, fps, vids, fids = load_embedding_and_meta(folder)
        all_ids.extend(ids)
        all_vectors.append(vectors)
        all_filepaths.extend(fps)
        all_video_ids.extend(vids)
        all_frame_ids.extend(fids)

    # Ghép vectors lại
    all_vectors = np.concatenate(all_vectors, axis=0)
    all_vectors = all_vectors.astype(np.float32)
    dim = all_vectors.shape[1]

    # 4. Tạo collection Milvus
    collection = create_collection(args.collection_name, dim)

    # 5. Insert dữ liệu
    data = [all_ids, all_vectors, all_filepaths, all_video_ids, all_frame_ids]
    print("Inserting into Milvus in batches...")

    batch_size = 5000
    total = len(all_ids)

    for i in range(0, total, batch_size):
        j = min(i + batch_size, total)

        batch_data = [
            all_ids[i:j],              # int64
            all_vectors[i:j],          # float32 ndarray (KHÔNG tolist)
            all_filepaths[i:j],        # string
            all_video_ids[i:j],        # string
            all_frame_ids[i:j],        # int64
        ]

        print(f"  → inserting {i} .. {j}  ({j-i} rows)")
        collection.insert(batch_data)

        collection.flush()


    # 6. Tạo index
    print("Building index...")
    index_params = {
        "metric_type": "COSINE",
        "index_type": "HNSW",
        "params": {"M": 16, "efConstruction": 200}
    }
    collection.create_index(field_name="embedding", index_params=index_params)

    print("✔ DONE indexing all folders into Milvus!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--vectors-dir", required=True)
    parser.add_argument("--collection-name", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default="19530")
    args = parser.parse_args()

    main(args)
