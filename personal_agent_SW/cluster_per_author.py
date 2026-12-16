"""저자별 학습 사례 임베딩을 UMAP과 HDBSCAN으로 군집화한다.

처리 흐름은 임베딩 L2 정규화, 저자별 학습 사례 선별, 차원 축소,
밀도 기반 군집화, 선택적 노이즈 재배정, 시드 안정성 평가 순서이다.
DBCV와 노이즈 비율은 재배정 전 라벨을 기준으로 계산한다.

입력:
    DATA_DIR의 COMMENTS_refined.pkl, SPLITS.pkl 및 EMB_DIR의 임베딩 pickle.
출력:
    OUT_DIR/cluster의 군집 결과, 학습 모델 pickle 및 Markdown 보고서.
실행:
    scripts 디렉터리에서 python 01_cluster_per_author.py [mode]

경로는 실행 작업 디렉터리 기준이다.
저장한 모델은 UMAP 변환과 HDBSCAN 근사 예측에 사용할 수 있다.
pickle 입력은 신뢰할 수 있는 프로젝트 산출물만 사용한다.
"""

import os
import sys
import pickle
from pathlib import Path
import warnings

import numpy as np
import umap
import hdbscan as hdbscan_pkg
from hdbscan.validity import validity_index
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")

# ===================== 경로 =====================
DATA_DIR = "../data/solar_data"
EMB_DIR = "../outputs/emb"
OUT_DIR = "../output"
MODES = ["postinfo"]

SPLIT = "train-0"

# ===================== 기본 군집 설정 =====================
N_COMPONENTS = 15  # UMAP 목표 차원 수
N_NEIGHBORS = 10  # UMAP 이웃 수
MIN_CLUSTER_SIZE = 3  # 군집을 구성하는 최소 사례 수
UMAP_MIN_DIST = 0.0
UMAP_METRIC = "cosine"
HDBSCAN_METRIC = "euclidean"

# ===================== 밀도 추정 및 노이즈 처리 설정 =====================
HDBSCAN_MIN_SAMPLES = 2  # None이면 min_cluster_size와 동일
CLUSTER_SELECTION_METHOD = "leaf"
ASSIGN_NOISE = True

SEED = 42  # 저장되는 라벨을 만드는 시드
SEEDS_CHECK = [42, 0, 7, 123, 2026]  # 안정성 리포트용
RUN_STABILITY_CHECK = True  # 시드 간 DBCV/클러스터 수 변동 보고

MIN_POSTS = 20  # 이보다 적은 사용자는 스킵
SAVE_MODELS = True  # 차원 축소 및 군집 모델 저장

JLAB = {1: "Acceptable", 0: "Unacceptable"}


def _load_pickle(path):
    """신뢰할 수 있는 pickle 파일을 읽고 파일 핸들을 닫은 뒤 객체를 반환한다."""
    with open(path, "rb") as file:
        return pickle.load(file)


def _save_pickle(payload, path):
    """객체를 기존 기본 프로토콜의 pickle로 저장하고 파일 핸들을 닫는다."""
    with open(path, "wb") as file:
        pickle.dump(payload, file)


def sf(x):
    """누락값(None 또는 실수)을 빈 문자열로 바꾸고 나머지는 문자열로 반환한다.

    기존 데이터 전처리 규칙에 따라 NaN뿐 아니라 모든 float를 누락값으로 취급한다.
    """
    return "" if x is None or isinstance(x, float) else str(x)


# ===================== 로딩 =====================
def _load_embeddings(emb_path):
    """pickle 임베딩을 읽어 SID별 L2 정규화 float32 벡터 사전으로 반환한다.

    {sid: vector}와 {"ID": [...], "embedding": [...]} 형식을 지원한다.
    파일이 없거나 지원하지 않는 형식 또는 빈 사전이면 SystemExit를 발생시킨다.
    """
    if not os.path.exists(emb_path):
        raise SystemExit(f"임베딩 파일 없음: {emb_path}")
    d = _load_pickle(emb_path)
    if not isinstance(d, dict):
        raise SystemExit(f"지원 안 되는 임베딩 형식: {type(d)}")

    if "ID" in d and "embedding" in d:
        items = zip(d["ID"], d["embedding"])
    else:
        items = d.items()

    sid_vec = {}
    for sid, v in items:
        v = np.asarray(v, np.float32)
        sid_vec[sid] = v / (np.linalg.norm(v) + 1e-12)  # L2 정규화(코사인용)
    if not sid_vec:
        raise SystemExit(f"임베딩이 비었음: {emb_path}")
    return sid_vec


def _collect_train_sids(C, SP, emb_ids):
    """저자별로 댓글과 임베딩이 모두 존재하는 학습 SID 목록을 반환한다.

    C는 저자별 댓글 사전, SP는 저자별 분할 사전, emb_ids는 임베딩 SID 집합이다.
    SPLIT에 해당하는 SID를 중복 제거하고 정렬하여 임베딩과 라벨 순서를 고정한다.
    """
    user_sids = {}
    for author, splits in SP.items():
        keep = [
            sid for sid in splits[SPLIT] if sid in C.get(author, {}) and sid in emb_ids
        ]
        user_sids[author] = sorted(set(keep))
    return user_sids


# ===================== 클러스터링 =====================
def _assign_noise(Z, labels):
    """노이즈(-1)를 축소 공간에서 가장 가까운 비노이즈 점의 라벨로 재배정한다.

    Z는 사례별 축소 좌표, labels는 같은 순서의 원본 라벨이다.
    입력 라벨을 복사하며 노이즈가 없거나 모든 점이 노이즈이면 그대로 반환한다.
    """
    labels = labels.copy()
    noise = labels == -1
    core = ~noise
    if not noise.any() or core.sum() == 0:
        return labels
    nn = NearestNeighbors(n_neighbors=1, metric=HDBSCAN_METRIC).fit(Z[core])
    idx = nn.kneighbors(Z[noise], return_distance=False)[:, 0]
    labels[noise] = labels[core][idx]
    return labels


def _dbcv(Z, labels):
    """재배정 전 라벨의 DBCV를 계산하고 계산 불가 또는 비유한 값이면 None을 반환한다.

    노이즈를 제외한 군집이 둘 미만인 경우에도 None을 반환한다.
    개별 품질 지표 계산 실패가 전체 저자 처리를 중단하지 않도록 예외를 흡수한다.
    """
    if len(set(labels.tolist()) - {-1}) < 2:
        return None
    try:
        dv = validity_index(Z, labels, metric=HDBSCAN_METRIC)
        return float(dv) if np.isfinite(dv) else None
    except Exception:
        return None


def _fit_one(X, seed, keep_models=False):
    """한 저자의 임베딩 행렬 X를 주어진 시드로 축소하고 군집화한다.

    표본 수에 맞게 이웃 수와 차원을 제한하며 유효한 설정을 만들 수 없으면
    None을 반환한다. UMAP 또는 HDBSCAN 학습 중 발생한 예외는 호출자에게 전파한다.
    반환 사전에는 좌표, 원본 라벨, 품질 지표와 실제 적용 설정이 들어간다.
    keep_models가 참이면 새 사례 예측에 사용할 학습 모델도 포함한다.
    """
    n = len(X)
    nn = int(min(N_NEIGHBORS, n - 1))
    dim = int(min(N_COMPONENTS, n - 2))
    if nn < 2 or dim < 2:
        return None

    reducer = umap.UMAP(
        n_neighbors=nn,
        min_dist=UMAP_MIN_DIST,
        n_components=dim,
        metric=UMAP_METRIC,
        random_state=seed,
    )
    Z = np.ascontiguousarray(reducer.fit_transform(X), dtype=np.float64)

    clusterer = hdbscan_pkg.HDBSCAN(
        min_cluster_size=MIN_CLUSTER_SIZE,
        min_samples=HDBSCAN_MIN_SAMPLES,
        metric=HDBSCAN_METRIC,
        cluster_selection_method=CLUSTER_SELECTION_METHOD,
        gen_min_span_tree=True,
        prediction_data=True,
    )
    raw = np.asarray(clusterer.fit_predict(Z), dtype=int)

    out = {
        "Z": Z,
        "raw": raw,
        "n_clusters": len(set(raw.tolist()) - {-1}),
        "noise_ratio": float(np.mean(raw == -1)),
        "dbcv": _dbcv(Z, raw),
        "eff_dim": dim,
        "eff_nn": nn,
        "clipped": bool(dim < N_COMPONENTS or nn < N_NEIGHBORS),
    }
    if keep_models:
        out["reducer"] = reducer
        out["clusterer"] = clusterer
    return out


def _cluster_one(X, keep_models=False):
    """저장용 라벨과 원본 군집 품질 및 시드 간 안정성 지표를 반환한다.

    SEED 결과에만 선택적 노이즈 재배정을 적용한다. 안정성 지표는
    SEEDS_CHECK의 원본 군집 수와 유효 DBCV에 대한 표본 표준편차다.
    표본 부족 시 None을 반환하며 반환 사전에서는 임시 축소 좌표를 제거한다.
    """
    base = _fit_one(X, SEED, keep_models=keep_models)
    if base is None:
        return None

    base["labels"] = (
        _assign_noise(base["Z"], base["raw"]) if ASSIGN_NOISE else base["raw"]
    )

    if RUN_STABILITY_CHECK and len(SEEDS_CHECK) > 1:
        ks, ds = [], []
        for s in SEEDS_CHECK:
            r = base if s == SEED else _fit_one(X, s)
            if r is None:
                continue
            ks.append(r["n_clusters"])
            if r["dbcv"] is not None:
                ds.append(r["dbcv"])
        base["k_std"] = float(np.std(ks, ddof=1)) if len(ks) > 1 else 0.0
        base["dbcv_std"] = float(np.std(ds, ddof=1)) if len(ds) > 1 else None
    else:
        base["k_std"] = None
        base["dbcv_std"] = None

    base.pop("Z", None)
    return base


# ===================== 실행 =====================
def run(mode):
    """지정한 임베딩 mode의 모든 대상 저자를 처리하고 산출물을 저장한다.

    MIN_POSTS 이상인 저자만 처리한다. 반환값은 config와 authors를 갖는
    군집 결과 사전이며 저장 pickle과 같은 구조다. 원본 라벨과 재배정 라벨을
    함께 저장하고 SAVE_MODELS가 참이면 학습 모델을 별도 파일로 저장한다.
    """
    emb_path = f"{EMB_DIR}/sid_embeddings_{mode}_abst_value.pkl"
    print(
        f"\n########## MODE = {mode}  "
        f"(nc={N_COMPONENTS}, nn={N_NEIGHBORS}, mcs={MIN_CLUSTER_SIZE}, "
        f"ms={HDBSCAN_MIN_SAMPLES}, sel={CLUSTER_SELECTION_METHOD}) ##########"
    )

    C = _load_pickle(f"{DATA_DIR}/COMMENTS_refined.pkl")
    SP = _load_pickle(f"{DATA_DIR}/SPLITS.pkl")
    sid_vec = _load_embeddings(emb_path)
    user_sids = _collect_train_sids(C, SP, set(sid_vec))

    result, models = {}, {}
    md = [
        f"# per-author 클러스터링 ({mode})",
        "",
        f"- nc={N_COMPONENTS}, nn={N_NEIGHBORS}, "
        f"min_cluster_size={MIN_CLUSTER_SIZE}, "
        f"min_samples={HDBSCAN_MIN_SAMPLES}, "
        f"selection={CLUSTER_SELECTION_METHOD}",
        f"- assign_noise={ASSIGN_NOISE}, seed={SEED}",
        "",
    ]
    n_ok = n_clipped = 0

    for author, sids in sorted(user_sids.items()):
        if len(sids) < MIN_POSTS:
            continue
        X = np.array([sid_vec[s] for s in sids], dtype=np.float64)
        out = _cluster_one(X, keep_models=SAVE_MODELS)
        if out is None:
            continue

        labels = out["labels"]
        n_ok += 1
        n_clipped += int(out["clipped"])

        result[author] = {
            "sids": sids,
            "labels": {s: int(l) for s, l in zip(sids, labels)},
            "raw_labels": {s: int(l) for s, l in zip(sids, out["raw"])},
            "n_clusters": out["n_clusters"],
            "noise_ratio": out["noise_ratio"],
            "dbcv": out["dbcv"],
            "eff_dim": out["eff_dim"],
            "eff_nn": out["eff_nn"],
            "clipped": out["clipped"],
            "k_std": out["k_std"],
            "dbcv_std": out["dbcv_std"],
        }
        if SAVE_MODELS:
            models[author] = {
                "reducer": out["reducer"],
                "clusterer": out["clusterer"],
                "sids": sids,
            }

        dbcv_s = f"{out['dbcv']:.3f}" if out["dbcv"] is not None else "  nan"
        std_s = f"±{out['dbcv_std']:.3f}" if out["dbcv_std"] is not None else ""
        clip_s = f" clip(dim={out['eff_dim']})" if out["clipped"] else ""
        tag = " (재배정)" if ASSIGN_NOISE else ""
        print(
            f"  {author:>12}  posts={len(sids):>3}  k={out['n_clusters']:>2}  "
            f"noise={out['noise_ratio']:.2f}{tag}  dbcv={dbcv_s}{std_s}{clip_s}"
        )

        md.append(
            f"## {author}  (posts={len(sids)}, clusters={out['n_clusters']}, "
            f"noise={out['noise_ratio']:.2f}{tag}, dbcv={dbcv_s}{std_s})"
        )
        for cid in sorted(set(labels.tolist())):
            name = "noise" if cid == -1 else f"cluster {cid}"
            members = [s for s, l in zip(sids, labels) if l == cid]
            md.append(f"- **{name}** ({len(members)})")
            for s in members:
                meta = C[author].get(s, {})
                md.append(
                    f"    - `{s}` [{JLAB.get(meta.get('judgment'), '?')}] "
                    f"{sf(meta.get('title'))[:70]}"
                )
        md.append("")

    cdir = f"{OUT_DIR}/cluster"
    os.makedirs(cdir, exist_ok=True)
    stem = f"{mode}_nc{N_COMPONENTS}_nn{N_NEIGHBORS}"

    payload = {
        "config": {
            "mode": mode,
            "split": SPLIT,
            "n_components": N_COMPONENTS,
            "n_neighbors": N_NEIGHBORS,
            "umap_min_dist": UMAP_MIN_DIST,
            "umap_metric": UMAP_METRIC,
            "min_cluster_size": MIN_CLUSTER_SIZE,
            "min_samples": HDBSCAN_MIN_SAMPLES,
            "cluster_selection_method": CLUSTER_SELECTION_METHOD,
            "hdbscan_metric": HDBSCAN_METRIC,
            "assign_noise": ASSIGN_NOISE,
            "seed": SEED,
            "min_posts": MIN_POSTS,
        },
        "authors": result,
    }
    pkl_path = f"{cdir}/clusters_{stem}.pkl"
    _save_pickle(payload, pkl_path)
    Path(f"{cdir}/clusters_{mode}_report.md").write_text(
        "\n".join(md), encoding="utf-8"
    )

    if SAVE_MODELS:
        mdl_path = f"{cdir}/models_{stem}.pkl"
        _save_pickle(models, mdl_path)

    ks = [r["n_clusters"] for r in result.values()]
    ns = [r["noise_ratio"] for r in result.values()]
    ds = [r["dbcv"] for r in result.values() if r["dbcv"] is not None]
    print(
        f"\n대상 사용자 {n_ok}명 "
        f"(nc/nn 클리핑 {n_clipped}명 = {n_clipped/max(n_ok,1):.0%})"
    )
    if ks:
        print(f"  clusters  mean={np.mean(ks):.1f}  min={min(ks)}  max={max(ks)}")
        print(f"  noise     mean={np.mean(ns):.3f}")
    if ds:
        print(f"  dbcv      mean={np.mean(ds):.3f}  (n={len(ds)})")
    stds = [r["dbcv_std"] for r in result.values() if r["dbcv_std"] is not None]
    if stds:
        print(
            f"  seed σ    mean={np.mean(stds):.3f}  "
            f"— 시드 간 변동. dbcv 차이가 이보다 작으면 의미 없음"
        )
    print(f"\n저장:\n  {pkl_path}\n  {cdir}/clusters_{mode}_report.md")
    if SAVE_MODELS:
        print(f"  {mdl_path}")
    return payload


if __name__ == "__main__":
    modes = [sys.argv[1]] if len(sys.argv) > 1 else MODES
    for m in modes:
        run(m)
