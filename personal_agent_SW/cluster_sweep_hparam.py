"""저자별 UMAP·HDBSCAN 군집화의 하이퍼파라미터 조합을 평가한다.

축소 차원 수, 이웃 수, 최소 군집 크기를 여러 난수 시드에서 탐색한다.
동일한 저자·차원 수·이웃 수·시드에서는 UMAP 결과를 재사용한다.
각 지표를 시드별로 먼저 평균한 뒤 저자별 결과를 같은 가중치로 집계한다.
DBCV의 95% 신뢰구간은 저자별 평균의 표준오차에 1.96을 곱한 근사치다.

입력:
    DATA_DIR의 COMMENTS.pkl, SPLITS.pkl 및 EMB_DIR의 SID별 임베딩 pickle.
출력:
    OUT_DIR/cluster/umap_sweep_{mode}.csv 및 표준 출력 평가표.
실행:
    scripts 디렉터리에서 python 01_cluster_sweep_hparam.py

경로는 실행 작업 디렉터리 기준이다. HDBSCAN의 min_samples는
최소 군집 크기를 따르며 군집 선택 방식은 기본값인 eom을 사용한다.
pickle 입력은 신뢰할 수 있는 프로젝트 산출물만 사용한다.
"""

import os
import warnings
import pickle
from pathlib import Path

import numpy as np

import umap
from sklearn.manifold import trustworthiness
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors


import hdbscan as hdbscan_pkg
from hdbscan.validity import validity_index

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


DATA_DIR = "../data/solar_data"
EMB_DIR = "../outputs/emb"
OUT_DIR = "../output"
MODES = ["postinfo"]

SPLIT = "train-0"
GRID_MIN_CLUSTER_SIZE = [3, 5, 8]
# None이면 최소 군집 크기를 밀도 추정의 표본 수 기준으로 사용한다.
HDBSCAN_MIN_SAMPLES = None
HDBSCAN_METRIC = "euclidean"
UMAP_MIN_DIST = 0.0
UMAP_METRIC = "cosine"
GRID_N_COMPONENTS = [5, 10, 15]
GRID_N_NEIGHBORS = [10, 15, 20, 25, 30]
SEEDS = [42, 0, 7, 123, 2026]
KNN_EVAL = 10
MIN_POSTS_FOR_SWEEP = 20
METRIC_KEYS = [
    "dbcv_true",
    "dbcv_rv",
    "noise_ratio",
    "trustworthiness",
    "knn_pres",
    "silhouette",
    "k",
]


def _load_pickle(path):
    """신뢰할 수 있는 pickle 파일을 읽고 파일 핸들을 닫은 뒤 객체를 반환한다."""
    with open(path, "rb") as file:
        return pickle.load(file)


def _save_pickle(payload, path):
    """객체를 기존 기본 프로토콜의 pickle로 저장하고 파일 핸들을 닫는다."""
    with open(path, "wb") as file:
        pickle.dump(payload, file)


def _load_embeddings(emb_path):
    """SID별 임베딩 pickle을 읽어 L2 정규화한 float32 벡터 사전을 반환한다.

    입력은 {sid: vector} 형식이다. 파일이 없으면 SystemExit를 발생시킨다.
    """
    if not os.path.exists(emb_path):
        raise SystemExit(f"임베딩 파일 없음: {emb_path}")
    d = _load_pickle(emb_path)
    sid_vec = {}
    for sid, v in d.items():
        v = np.asarray(v, np.float32)
        sid_vec[sid] = v / (np.linalg.norm(v) + 1e-12)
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


def _knn_indices(A, k):
    """행렬 A의 각 행에 대해 자기 자신을 제외한 유클리드 최근접 이웃 인덱스를 반환한다.

    k는 표본 수에서 1을 뺀 값 이하로 제한하며 첫 번째 이웃을 자신으로 간주한다.
    """
    k = min(k, len(A) - 1)
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(A)
    return nn.kneighbors(A, return_distance=False)[:, 1:]


def _knn_preservation(ix_src, Z, k):
    """원본 이웃 ix_src와 축소 좌표 Z의 이웃 집합 간 평균 보존 비율을 반환한다.

    각 사례의 공통 이웃 수를 유효 k로 나누어 평균한다. 이웃이 없으면 None이다.
    """
    k = min(k, len(Z) - 1)
    if k < 1:
        return None
    iz = _knn_indices(Z, k)
    return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(ix_src, iz)]))


def _cluster_metrics(Z, min_cluster_size):
    """축소 좌표 Z에 HDBSCAN을 적용하고 군집 품질 지표 사전을 반환한다.

    군집 수, 노이즈 비율, 실제 DBCV, relative_validity 근사 지표 및
    비노이즈 사례의 실루엣을 계산한다. 정의할 수 없거나 계산에 실패한
    선택적 품질 지표는 None으로 보존하며 군집 학습 오류는 전파한다.
    """
    clusterer = hdbscan_pkg.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=HDBSCAN_MIN_SAMPLES,
        metric=HDBSCAN_METRIC,
        gen_min_span_tree=True,
    )
    labels = np.asarray(clusterer.fit_predict(Z), dtype=int)

    noise_ratio = float(np.mean(labels == -1))
    k_clusters = len(set(labels.tolist()) - {-1})

    dbcv_rv = None
    if k_clusters >= 2:
        try:
            dbcv_rv = float(clusterer.relative_validity_)
        except Exception:
            dbcv_rv = None

    dbcv_true = None
    if k_clusters >= 2:
        try:
            dv = validity_index(Z, labels, metric=HDBSCAN_METRIC)
            dbcv_true = float(dv) if np.isfinite(dv) else None
        except Exception:
            dbcv_true = None

    sil = None
    mask = labels != -1
    if k_clusters >= 2 and mask.sum() >= 3:
        try:
            sil = float(silhouette_score(Z[mask], labels[mask]))
        except Exception:
            sil = None

    return {
        "k": k_clusters,
        "noise_ratio": noise_ratio,
        "dbcv_true": dbcv_true,
        "dbcv_rv": dbcv_rv,
        "silhouette": sil,
    }


def _eval_user_seed(X, ix_src, n_components, n_neighbors, mcs_list, seed):
    """한 저자·시드·UMAP 설정을 평가하고 최소 군집 크기별 지표를 반환한다.

    X는 원본 임베딩, ix_src는 원본 최근접 이웃 인덱스다. UMAP을 한 번만
    학습하여 mcs_list 전체에서 재사용한다. 표본 또는 유효 차원이 부족하면
    None을 반환한다. 실제 이웃 수와 축소 차원은 표본 수에 맞춰 제한한다.
    """
    n = len(X)
    if n < MIN_POSTS_FOR_SWEEP:
        return None
    nn = int(min(n_neighbors, n - 1))
    dim = int(min(n_components, n - 2))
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

    base = {
        "trustworthiness": float(
            trustworthiness(X, Z, n_neighbors=min(KNN_EVAL, n - 1))
        ),
        "knn_pres": _knn_preservation(ix_src, Z, KNN_EVAL),
    }
    return {mcs: {**base, **_cluster_metrics(Z, mcs)} for mcs in mcs_list}


def _nanmean(xs):
    """None과 비유한 값을 제외한 평균을 반환하고 유효값이 없으면 None을 반환한다."""
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(xs)) if xs else None


def _mean_std_ci(vals):
    """유한값의 평균, 표본 표준편차, 정규 근사 95% 신뢰구간 반폭을 반환한다.

    유효값이 없으면 세 값 모두 NaN이다. 값이 하나이면 표준편차와 반폭은 0이다.
    """
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    if not vals:
        return float("nan"), float("nan"), float("nan")
    a = np.asarray(vals, float)
    m = float(a.mean())
    s = float(a.std(ddof=1)) if len(a) > 1 else 0.0
    ci = 1.96 * s / np.sqrt(len(a)) if len(a) > 1 else 0.0
    return m, s, ci


def _fmt(x, nd=4):
    """유한한 수를 소수점 nd자리로 표시하고 누락값은 nan 문자열로 표시한다."""
    return f"{x:.{nd}f}" if x is not None and np.isfinite(x) else " nan"


def run(mode):
    """mode별 임베딩에서 설정 조합과 시드를 탐색하고 CSV 행 목록을 반환한다.

    저자별 원본 임베딩과 이웃 인덱스를 캐시한다. 시드별 평가값을 저자 안에서
    평균한 후 저자 간 집계값을 출력·저장한다. users는 평가된 저자 수이므로
    개별 지표의 유효 표본 수와는 다를 수 있다.
    """
    emb_path = f"{EMB_DIR}/sid_embeddings_{mode}_abst_value.pkl"
    print(f"\n########## MODE = {mode} ##########")

    C = _load_pickle(f"{DATA_DIR}/COMMENTS.pkl")
    SP = _load_pickle(f"{DATA_DIR}/SPLITS.pkl")
    sid_vec = _load_embeddings(emb_path)

    user_sids = _collect_train_sids(C, SP, set(sid_vec))

    user_X, user_knn = {}, {}
    for author, sids in user_sids.items():
        if len(sids) < MIN_POSTS_FOR_SWEEP:
            continue
        X = np.array([sid_vec[s] for s in sids], dtype=np.float64)
        user_X[author] = X
        user_knn[author] = _knn_indices(X, KNN_EVAL)
    print(f"스윕 대상 유저: {len(user_X)} / 전체 {len(user_sids)}")

    n_fits = len(GRID_N_COMPONENTS) * len(GRID_N_NEIGHBORS) * len(user_X) * len(SEEDS)
    print(
        f"UMAP fit {n_fits}회 예상 "
        f"(min_cluster_size {len(GRID_MIN_CLUSTER_SIZE)}종은 Z 재사용)"
    )

    # 저자 안에서 시드를 평균한 후 저자 간 통계를 계산한다.
    rows = []
    for nc in GRID_N_COMPONENTS:
        for nn in GRID_N_NEIGHBORS:
            per_user = {
                mcs: {m: [] for m in METRIC_KEYS} for mcs in GRID_MIN_CLUSTER_SIZE
            }
            seed_stds = {mcs: [] for mcs in GRID_MIN_CLUSTER_SIZE}
            n_eval = {mcs: 0 for mcs in GRID_MIN_CLUSTER_SIZE}

            for author, X in user_X.items():
                seed_res = [
                    _eval_user_seed(
                        X, user_knn[author], nc, nn, GRID_MIN_CLUSTER_SIZE, sd
                    )
                    for sd in SEEDS
                ]
                seed_res = [r for r in seed_res if r is not None]
                if not seed_res:
                    continue
                for mcs in GRID_MIN_CLUSTER_SIZE:
                    res = [r[mcs] for r in seed_res]
                    n_eval[mcs] += 1
                    for m in METRIC_KEYS:
                        per_user[mcs][m].append(_nanmean([x[m] for x in res]))
                    dts = [x["dbcv_true"] for x in res if x["dbcv_true"] is not None]
                    if len(dts) > 1:
                        seed_stds[mcs].append(float(np.std(dts, ddof=1)))

            for mcs in GRID_MIN_CLUSTER_SIZE:
                pu = per_user[mcs]
                dbt_m, dbt_s, dbt_ci = _mean_std_ci(pu["dbcv_true"])
                rows.append(
                    {
                        "n_components": nc,
                        "n_neighbors": nn,
                        "min_cluster_size": mcs,
                        "users": n_eval[mcs],
                        "DBCV_true": dbt_m,
                        "DBCV_true_std": dbt_s,
                        "DBCV_true_ci95": dbt_ci,
                        "DBCV_rv": _nanmean(pu["dbcv_rv"]),
                        "seed_std": (
                            float(np.mean(seed_stds[mcs]))
                            if seed_stds[mcs]
                            else float("nan")
                        ),
                        "noise_ratio": _nanmean(pu["noise_ratio"]),
                        "trustworthiness": _nanmean(pu["trustworthiness"]),
                        "knn_pres": _nanmean(pu["knn_pres"]),
                        "silhouette": _nanmean(pu["silhouette"]),
                        "mean_k": _nanmean(pu["k"]),
                    }
                )
                r = rows[-1]
                print(
                    f"  nc={nc:>2} nn={nn:>2} mcs={mcs:>2} | DBCVt={_fmt(r['DBCV_true'])}"
                    f"±{_fmt(r['DBCV_true_ci95'])}  rv={_fmt(r['DBCV_rv'])}  "
                    f"seedσ={_fmt(r['seed_std'])}  noise={_fmt(r['noise_ratio'],3)}  "
                    f"tw={_fmt(r['trustworthiness'])}  (users={n_eval[mcs]})"
                )

    _report(rows)
    _save_csv(rows, mode)
    return rows


def _report(rows):
    """설정별 집계 행 목록을 사람이 읽을 수 있는 콘솔 표로 출력한다."""
    hdr = (
        f"{'nc':>3} {'nn':>3} {'mcs':>4} | {'DBCV_true(±ci)':>18} {'DBCVrv':>7} "
        f"{'seedσ':>6} {'noise':>6} {'trust':>6} {'knn':>5} {'sil':>6} {'k':>4}"
    )
    print("\n" + hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r['n_components']:>3} {r['n_neighbors']:>3} {r['min_cluster_size']:>4} | "
            f"{_fmt(r['DBCV_true']):>7}±{_fmt(r['DBCV_true_ci95']):<9} "
            f"{_fmt(r['DBCV_rv']):>7} {_fmt(r['seed_std']):>6} {_fmt(r['noise_ratio'],3):>6} "
            f"{_fmt(r['trustworthiness']):>6} {_fmt(r['knn_pres'],3):>5} "
            f"{_fmt(r['silhouette']):>6} {_fmt(r['mean_k'],1):>4}"
        )


def _save_csv(rows, mode):
    """집계 행을 정해진 열 순서로 CSV에 저장하고 저장 경로를 출력한다.

    실수는 소수점 6자리, None은 문자열로 기록한다.
    """
    cdir = f"{OUT_DIR}/cluster"
    os.makedirs(cdir, exist_ok=True)
    csv_path = f"{cdir}/umap_sweep_{mode}.csv"
    cols = [
        "n_components",
        "n_neighbors",
        "min_cluster_size",
        "users",
        "DBCV_true",
        "DBCV_true_std",
        "DBCV_true_ci95",
        "DBCV_rv",
        "seed_std",
        "noise_ratio",
        "trustworthiness",
        "knn_pres",
        "silhouette",
        "mean_k",
    ]
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(
                ",".join(
                    f"{r[c]:.6f}" if isinstance(r[c], float) else str(r[c])
                    for c in cols
                )
                + "\n"
            )
    print(f"\nsaved -> {csv_path}")


if __name__ == "__main__":
    for _mode in MODES:
        run(_mode)
