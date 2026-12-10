"""
Self-contained EPFL-IVRL/ShapeNetSDF + tiange/Cap3D dataset bootstrapper on Colab NVMe (/content/work).
Zero Google Drive dependency: downloads official parquet shards directly from Hugging Face,
uses zero-copy PyArrow flattening, preserves exact official train / val / test splits,
and extracts OpenCLIP ViT-B-32 + Flan-T5-base text embeddings for matched Chair IDs.
"""
import argparse
import json
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from cfsd.io_utils import get_device_and_amp, safe_json_save, safe_load, safe_torch_save


def _extract_col_f16(tbl, col_name: str, n_rows: int, n_pts: int, src_dim: int = 4, keep_dim: int = 4) -> torch.Tensor:
    arr = tbl.column(col_name).combine_chunks()
    flat = arr
    while hasattr(flat, "values"):
        flat = flat.values
    np_arr = flat.to_numpy(zero_copy_only=False)
    total_per_row = np_arr.size // n_rows
    pts_avail = total_per_row // src_dim
    mat = np_arr.reshape(n_rows, pts_avail, src_dim)
    if pts_avail > n_pts:
        rng = np.random.default_rng(42)
        idx = rng.choice(pts_avail, size=n_pts, replace=False)
        mat = mat[:, idx, :keep_dim]
    else:
        mat = mat[:, :, :keep_dim]
    return torch.from_numpy(np.ascontiguousarray(mat.astype(np.float16, copy=False)))


def cache_category_splits(
    category: str,
    work_dir: str,
    repo_id: str = "EPFL-IVRL/ShapeNetSDF",
    max_train: int = 5500,
    max_val: int = 700,
    max_test: int = 700,
    n_gt: int = 16384,
    n_surf: int = 16384,
    n_unif: int = 8192,
    shard_size: int = 128,
):
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    cat_dir = os.path.join(work_dir, "data_cache", category.lower())
    idx_path = os.path.join(cat_dir, "dataset_index.json")
    if os.path.exists(idx_path):
        print(f"[DataCache] Reusing existing {idx_path}", flush=True)
        return json.load(open(idx_path))

    os.makedirs(cat_dir, exist_ok=True)
    api = HfApi()
    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    prefix = f"data/{category.lower()}/"
    tr_files = sorted([f for f in files if f.lower().startswith(prefix) and "/train-" in f.lower() and f.endswith(".parquet")])
    va_files = sorted([f for f in files if f.lower().startswith(prefix) and ("/val-" in f.lower() or "/validation-" in f.lower()) and f.endswith(".parquet")])
    te_files = sorted([f for f in files if f.lower().startswith(prefix) and "/test-" in f.lower() and f.endswith(".parquet")])
    print(f"[DataCache:{category}] Found parquets: train={len(tr_files)}, val={len(va_files)}, test={len(te_files)}", flush=True)

    index = {"repo_id": repo_id, "category": category, "splits": {}}
    split_specs = [("train", tr_files, max_train)]
    if va_files:
        split_specs.append(("val", va_files, max_val))
    if te_files:
        split_specs.append(("test", te_files, max_test))

    for sp_name, file_list, max_n in split_specs:
        sp_dir = os.path.join(cat_dir, sp_name)
        os.makedirs(sp_dir, exist_ok=True)
        buf_gt, buf_sf, buf_un, buf_ids = [], [], [], []
        buf_cnt, total_cnt, sh_idx = 0, 0, 0
        shards_meta = []
        t0 = time.time()

        def _flush():
            nonlocal buf_gt, buf_sf, buf_un, buf_ids, buf_cnt, sh_idx
            if buf_cnt == 0:
                return
            sh_p = os.path.join(sp_dir, f"shard_{sh_idx:03d}.pt")
            safe_torch_save(
                {
                    "gt": torch.cat(buf_gt, dim=0),
                    "surf": torch.cat(buf_sf, dim=0),
                    "unif": torch.cat(buf_un, dim=0),
                    "model_ids": list(buf_ids),
                },
                sh_p,
            )
            shards_meta.append({"shard_idx": sh_idx, "count": buf_cnt, "shard_pt": sh_p})
            sh_idx += 1
            buf_gt, buf_sf, buf_un, buf_ids, buf_cnt = [], [], [], [], 0

        for fp in file_list:
            if total_cnt >= max_n:
                break
            local_p = hf_hub_download(repo_id=repo_id, filename=fp, repo_type="dataset")
            tbl = pq.read_table(local_p)
            cols = set(tbl.column_names)
            take = min(tbl.num_rows, max_n - total_cnt)
            tbl = tbl.slice(0, take)
            gt_col = next((c for c in ("groundtruth", "gt_surface", "surface_points", "gt") if c in cols), None)
            sf_col = next((c for c in ("surface", "near_surface", "surf_sdf", "surf") if c in cols), None)
            un_col = next((c for c in ("uniform", "unif_sdf", "unif") if c in cols), None)
            id_col = next((c for c in ("model_id", "id", "shape_id") if c in cols), None)

            gt_t = _extract_col_f16(tbl, gt_col, take, n_gt, src_dim=4, keep_dim=3)
            sf_t = _extract_col_f16(tbl, sf_col, take, n_surf, src_dim=4, keep_dim=4)
            un_t = _extract_col_f16(tbl, un_col, take, n_unif, src_dim=4, keep_dim=4)
            ids = [str(x) for x in tbl.column(id_col).to_pylist()] if id_col else [f"{category}_{sp_name}_{total_cnt+i}" for i in range(take)]

            # Split into uniform shard_size chunks
            pos = 0
            while pos < take:
                need = shard_size - buf_cnt
                step = min(need, take - pos)
                buf_gt.append(gt_t[pos : pos + step])
                buf_sf.append(sf_t[pos : pos + step])
                buf_un.append(un_t[pos : pos + step])
                buf_ids.extend(ids[pos : pos + step])
                buf_cnt += step
                pos += step
                if buf_cnt >= shard_size:
                    _flush()
            total_cnt += take
            if total_cnt % 512 == 0 or total_cnt >= max_n:
                print(f"  [{category}:{sp_name}] cached {total_cnt} shapes ({time.time()-t0:.1f}s)", flush=True)
        _flush()
        index["splits"][sp_name] = {"count": total_cnt, "shards": shards_meta}
        print(f"[DataCache:{category}:{sp_name}] DONE: {total_cnt} shapes in {len(shards_meta)} shards ({time.time()-t0:.1f}s)", flush=True)

    safe_json_save(index, idx_path)
    return index


def build_cap3d_text_embeddings(idx_d: dict, work_dir: str, device: str = "cuda"):
    """Download Cap3D automated ShapeNet captions from HF and encode with OpenCLIP + Flan-T5-base."""
    out_p = os.path.join(work_dir, "data_cache", idx_d["category"].lower(), "cap3d_text_pack.pt")
    if os.path.exists(out_p):
        print(f"[TextPack] Reusing {out_p}", flush=True)
        return out_p

    import pandas as pd
    from huggingface_hub import HfApi, hf_hub_download
    import open_clip
    from transformers import AutoTokenizer, T5EncoderModel

    # Locate ShapeNet Cap3D caption csv on tiange/Cap3D
    api = HfApi()
    cap_map = {}
    try:
        files = api.list_repo_files("tiange/Cap3D", repo_type="dataset")
        csv_cands = [f for f in files if "shapenet" in f.lower() and f.endswith(".csv")]
        if not csv_cands:
            csv_cands = [f for f in files if "automated" in f.lower() and f.endswith(".csv")]
        print(f"[TextPack] Cap3D CSV candidates: {csv_cands[:5]}", flush=True)
        for cf in csv_cands[:2]:
            lp = hf_hub_download("tiange/Cap3D", filename=cf, repo_type="dataset")
            df = pd.read_csv(lp, header=None)
            for row in df.itertuples(index=False):
                uid = str(row[0]).strip().split("/")[-1].replace(".glb", "").replace(".obj", "")
                cap = str(row[1]).strip()
                cap_map[uid] = cap
        print(f"[TextPack] Loaded {len(cap_map)} Cap3D entries.", flush=True)
    except Exception as exc:
        print(f"[TextPack] Warning loading Cap3D ({exc}); falling back to category prompts.", flush=True)

    cat = idx_d["category"].lower()
    fallback_prompt = f"a 3d model of a {cat}"

    clip_m, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k", device=device)
    clip_m.eval()
    clip_tok = open_clip.get_tokenizer("ViT-B-32")
    t5_tok = AutoTokenizer.from_pretrained("google/flan-t5-base")
    t5_enc = T5EncoderModel.from_pretrained("google/flan-t5-base").to(device).eval()

    def _encode_list(captions):
        c_list, t_list, m_list = [], [], []
        for i in range(0, len(captions), 128):
            batch = captions[i : i + 128]
            with torch.no_grad():
                ce = F.normalize(clip_m.encode_text(clip_tok(batch).to(device)).float(), dim=-1).cpu().half()
                toks = t5_tok(batch, padding="max_length", truncation=True, max_length=72, return_tensors="pt").to(device)
                th = t5_enc(input_ids=toks["input_ids"], attention_mask=toks["attention_mask"]).last_hidden_state.float().cpu().half()
                tm = toks["attention_mask"].bool().cpu()
            c_list.append(ce); t_list.append(th); m_list.append(tm)
        return torch.cat(c_list), torch.cat(t_list), torch.cat(m_list)

    pack = {"category": cat}
    for sp in idx_d["splits"].keys():
        mids = []
        for sh in idx_d["splits"][sp]["shards"]:
            mids.extend(safe_load(sh["shard_pt"])["model_ids"])
        caps = []
        matched = 0
        for mid in mids:
            key = str(mid).split("/")[-1].strip()
            if key in cap_map:
                caps.append(cap_map[key]); matched += 1
            else:
                caps.append(fallback_prompt)
        short_caps = [c.split(".")[0][:120] for c in caps]
        print(f"[TextPack:{sp}] Matched {matched}/{len(mids)} ({100*matched/max(1,len(mids)):.1f}%) Cap3D captions", flush=True)
        c_nat, t_nat, m_nat = _encode_list(caps)
        c_sh, t_sh, m_sh = _encode_list(short_caps)
        prefix = "tr" if sp == "train" else ("va" if sp == "val" else "te")
        pack[f"{prefix}_clip_nat"] = c_nat
        pack[f"{prefix}_t5_nat"] = t_nat
        pack[f"{prefix}_m_nat"] = m_nat
        pack[f"{prefix}_clip_short"] = c_sh
        pack[f"{prefix}_t5_short"] = t_sh
        pack[f"{prefix}_m_short"] = m_sh
        pack[f"{prefix}_captions"] = caps
        pack[f"{prefix}_backless"] = [("stool" in c.lower() or "bench" in c.lower() or "ottoman" in c.lower()) for c in caps]

    del clip_m, t5_enc
    torch.cuda.empty_cache()
    safe_torch_save(pack, out_p)
    print(f"[TextPack] Saved -> {out_p}", flush=True)
    return out_p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", default="/content/work")
    ap.add_argument("--category", default="chair")
    ap.add_argument("--max_train", type=int, default=5500)
    ap.add_argument("--max_val", type=int, default=700)
    ap.add_argument("--max_test", type=int, default=700)
    ap.add_argument("--with_text", action="store_true")
    args = ap.parse_args()
    idx = cache_category_splits(args.category, args.work_dir, max_train=args.max_train, max_val=args.max_val, max_test=args.max_test)
    if args.with_text:
        device, _, _, _ = get_device_and_amp()
        build_cap3d_text_embeddings(idx, args.work_dir, device=device)
