"""군집에 속한 사례의 가치 충돌을 LLM으로 Schwartz 가치 축에 매핑한다.

사례별 가치 우선순위(A > B)를 두 가치 극으로 구성된 무방향 축(A ↔ B)으로
변환하고, 동일 군집 내에서 정규화한 축별로 사례를 병합한다. 유효한 축이
없는 사례는 개별 미분류 항목으로 보존하며 하나의 사례가 여러 축에 속할 수 있다.

입력:
    COMMENTS_refined.pkl 및 OUT_DIR/cluster의 저자별 군집 결과.
출력:
    GRP_DIR의 그룹·원본 응답 pickle, Markdown 보고서, 배치 입출력 및 메타데이터.
실행:
    scripts 디렉터리에서
    python 02_llm_grouping.py [submit|status|collect|sync] [mode] [ALL|저자ID,...]
    생략 시 submit, postinfo, ALL을 사용한다.

submit은 유료 API 배치를 제출하고, status는 상태를 조회하며, collect는
완료된 결과를 수집한다. sync는 각 사례를 순차적으로 API에 요청한다.
OPENAI_API_KEY 환경 변수가 필요하다. 경로는 실행 작업 디렉터리 기준이며,
OUT_DIR에 지정한 위치에서 군집 결과를 읽는다.
pickle 입력은 신뢰할 수 있는 프로젝트 산출물만 사용한다.
"""

import hashlib
import json
import os
import pickle
import sys
from pathlib import Path

from openai import OpenAI

DATA_DIR = "../data/solar_data"
# 군집 입력과 그룹핑 산출물을 관리할 기준 디렉터리.
OUT_DIR = "../final_output"
COMMENTS_PKL = f"{DATA_DIR}/COMMENTS_refined.pkl"
GRP_DIR = f"{OUT_DIR}/grouping"


MODE = "postinfo"
AUTHORS = "ALL"
NC, NN = 15, 10
MODEL = "gpt-4o-mini"
MIN_MEMBERS = 2
TOP_K = 1  # 사례당 사용할 상위 대립(A>B) 개수 (1=주 대립만, 0=전체)


SEED = 42  # 재현성용 고정 시드
PROMPT_VERSION = "vc-s10-top1-en"

# 통제 가치 극 = Schwartz 기본 가치 10개 (이름, Schwartz central goal 정의). 축은 이 10개 이름으로만 구성.
VOCAB = [
    (
        "Self-Direction",
        "Independent thought and action — choosing, creating, exploring.",
    ),
    ("Stimulation", "Excitement, novelty, and challenge in life."),
    ("Hedonism", "Pleasure or sensuous gratification for oneself."),
    (
        "Achievement",
        "Personal success through demonstrating competence according to social standards.",
    ),
    (
        "Power",
        "Social status and prestige, control or dominance over people and resources.",
    ),
    (
        "Security",
        "Safety, harmony, and stability of society, of relationships, and of self.",
    ),
    (
        "Conformity",
        "Restraint of actions, inclinations, and impulses likely to upset or harm others or violate social expectations or norms.",
    ),
    (
        "Tradition",
        "Respect, commitment, and acceptance of the customs and ideas that one's culture or religion provides.",
    ),
    (
        "Benevolence",
        "Preserving and enhancing the welfare of those with whom one is in frequent personal contact (the in-group).",
    ),
    (
        "Universalism",
        "Understanding, appreciation, tolerance, and protection for the welfare of all people and for nature (including justice and fairness).",
    ),
]

VALUE_STRUCTURE = (
    "Circular order (adjacent = compatible, opposite = conflicting): "
    "Self-Direction–Stimulation–Hedonism–Achievement–Power–Security–"
    "Conformity–Tradition–Benevolence–Universalism (wraps around)"
)


# API 클라이언트는 실행 시 생성한다. 모듈을 읽는 것만으로는 키가 필요하지 않다.
JLAB = {1: "문제없음", 0: "잘못함"}
VALID_NAMES = [n for n, _ in VOCAB]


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


def _obs(com):
    """사례 사전의 abst_value를 줄바꿈과 세미콜론으로 나누어 가치 대립 목록을 반환한다.

    빈 항목을 제거하고 TOP_K개를 선택한다. TOP_K가 0이면 전체를 반환한다.
    """
    flat = [
        c.strip()
        for line in sf(com.get("abst_value")).strip().splitlines()
        for c in line.split(";")
        if c.strip()
    ]
    return flat[:TOP_K] if TOP_K else flat


def _case_prompt(com):
    """댓글과 가치 대립을 포함한 사례별 가치 축 변환 프롬프트를 반환한다.

    Schwartz의 10개 가치 이름과 정의, 원형 배치 및 JSON 출력 규칙을 포함한다.
    이 문자열은 배치와 동기 호출에서 공통으로 사용되며 prompt_sig의 기준이다.
    """
    poles = "\n".join(f"  - {name}: {desc}" for name, desc in VOCAB)
    flat = _obs(com)
    obs = "\n".join(f"  · {c}" for c in flat) if flat else "  · (none)"
    comment = " ".join(sf(com.get("comment")).split())
    return f"""Convert each "value conflict" in the case below into a conflict axis (A ↔ B) made of two Schwartz value poles.
# Value poles (use only the names in an axis)
{poles}
{VALUE_STRUCTURE}
# Rules
- Each "value conflict" has the form "A > B" (X prioritizes A over B). Map A and B each to one value pole above, then form the axis "pole(A) ↔ pole(B)".
- Map by the central goal definition, not by surface wording. e.g. "fairness in distributing resources" → Universalism (not Power).
- Use only the 10 pole names above. If both poles are identical, drop that conflict; remove duplicate axes.
Person X's comment: {comment}
Value conflicts:
{obs}
# Output (JSON only)
{{"axes": ["A ↔ B", "..."]}}"""


def _canon(p):
    """가치 극 문자열을 통제 어휘의 표준 이름으로 변환하고 매칭 실패 시 None을 반환한다.

    정확 일치를 우선하고 대소문자·하이픈·공백을 제거한 접두사와 포함 관계로
    보완한다. 여러 후보가 일치하면 VOCAB 순서에서 처음 만난 이름을 사용한다.
    """
    p = p.strip()
    if p in VALID_NAMES:
        return p
    norm = lambda s: s.casefold().replace("-", "").replace(" ", "")
    q = norm(p)
    for v in VALID_NAMES:
        n = norm(v)
        if q.startswith(n) or n.startswith(q) or n in q:
            return v
    return None


def load():
    """댓글 사전과 저자별 군집 사전을 읽고 사례 참조가 일치하는지 검사한다.

    config/authors 래퍼가 있는 군집과 저자 사전만 있는 이전 형식을 지원한다.
    군집 파일이 없거나 댓글에 없는 SID가 발견되면 SystemExit를 발생시킨다.
    """
    C = _load_pickle(COMMENTS_PKL)
    clu_path = f"{OUT_DIR}/cluster/clusters_{MODE}_nc{NC}_nn{NN}.pkl"
    if not os.path.exists(clu_path):
        raise SystemExit(f"클러스터 결과 없음: {clu_path}")
    payload = _load_pickle(clu_path)
    clusters = payload.get("authors", payload)

    miss = sum(
        1
        for a, info in clusters.items()
        for s in info["labels"]
        if s not in C.get(a, {})
    )
    if miss:
        raise SystemExit(
            f"COMMENTS_refined.pkl에 없는 sid {miss}건 — "
            f"댓글 데이터와 군집 결과의 사례 ID를 확인하세요: {COMMENTS_PKL}"
        )
    return C, clusters


def _authors(clusters):
    """AUTHORS 설정에 따라 군집 결과에 존재하는 대상 저자 목록을 반환한다."""
    return (
        sorted(clusters) if AUTHORS == "ALL" else [a for a in AUTHORS if a in clusters]
    )


def cluster_members(clusters, author, cid):
    """저자의 최종 군집 라벨이 cid와 같은 SID 목록을 입력 사전 순서대로 반환한다."""
    return [s for s, c in clusters[author]["labels"].items() if int(c) == int(cid)]


def pick_clusters(clusters):
    """선택한 저자에서 MIN_MEMBERS 이상인 (author, cid) 목록을 반환한다.

    기존 정책에 따라 -1 라벨도 크기 조건을 충족하면 대상에 포함한다.
    """
    out = []
    for author in _authors(clusters):
        for cid in sorted(set(int(c) for c in clusters[author]["labels"].values())):
            if len(cluster_members(clusters, author, cid)) >= MIN_MEMBERS:
                out.append((author, cid))
    return out


def case_targets(clusters):
    """대상 군집에 속한 (author, sid)를 중복 없이 최초 등장 순서대로 반환한다."""
    seen, out = set(), []
    for author, cid in pick_clusters(clusters):
        for sid in cluster_members(clusters, author, cid):
            k = (author, sid)
            if k not in seen:
                seen.add(k)
                out.append(k)
    return out


def prompt_sig():
    """고정 예시로 생성한 프롬프트의 MD5 앞 8자리를 변경 감지용으로 반환한다.

    보안 검증용 해시가 아니며 모델 응답이나 사례 데이터의 동일성을 보장하지 않는다.
    """
    return hashlib.md5(
        _case_prompt({"comment": "__C__", "abst_value": "__A__"}).encode()
    ).hexdigest()[:8]


def _cluster_axes(out, author, members):
    """사례별 원본 응답을 정규화해 군집 내 가치 축별 사례 목록으로 병합한다.

    out의 키는 author|sid이고 값의 axes에 축 문자열 목록이 들어간다.
    극 이름을 정규화하고 사전순으로 정렬해 축 방향을 제거한다. 동일 사례는
    같은 축에 한 번만 포함하며 유효 축이 없는 사례는 개별 미분류 항목으로 보존한다.
    """
    merged = {}  # 정준 축 → sids
    for sid in members:
        for raw in out.get(f"{author}|{sid}", {}).get("axes") or []:
            parts = [p for p in sf(raw).replace(">", "↔").split("↔") if p.strip()]
            poles = [_canon(p) for p in parts[:2]]
            if len(poles) < 2 or not all(poles) or poles[0] == poles[1]:
                continue
            axis = " ↔ ".join(sorted(poles[:2]))
            bucket = merged.setdefault(axis, [])
            if sid not in bucket:
                bucket.append(sid)
    axes = [{"axis": a, "member_sids": s} for a, s in merged.items() if s]
    cov = set().union(*[a["member_sids"] for a in axes]) if axes else set()
    for s in sorted(set(members) - cov):
        axes.append(
            {"axis": "Unclassified (single case)", "member_sids": [s], "_own": True}
        )
    return axes


def _write(C, clusters, out):
    """정규화 그룹과 원본 응답 pickle 및 판단 분포가 포함된 보고서를 저장한다.

    그룹 사전의 (author, cid) 키로 원래 군집 출처를 유지한다.
    사례가 여러 가치 축에 포함되더라도 보고서의 고유 사례 수는 중복 제거한다.
    """
    tag = "all" if AUTHORS == "ALL" else "_".join(AUTHORS)
    GRP, md = {}, [
        f"# 가치충돌 그룹핑 리포트 ({MODE}, authors={tag})",
        f"model={MODEL}, prompt={PROMPT_VERSION}",
        "",
    ]
    for author, cid in pick_clusters(clusters):
        members = cluster_members(clusters, author, cid)
        axes = _cluster_axes(out, author, members)
        GRP[(author, cid)] = axes  # 출처 cid는 키에 보존(프로필 단계 풀링용)
        uniq = len({s for ax in axes for s in ax["member_sids"]})
        md.append(
            f"\n---\n## {author} · cluster {cid}  (고유사례 {uniq}, 축 {len(axes)})"
        )
        for ax in axes:
            js = [C[author].get(s, {}).get("judgment") for s in ax["member_sids"]]
            md.append("")
            md.append(
                f"### [문제없음 {js.count(1)}/잘못함 {js.count(0)}] {ax['axis']}  (n={len(ax['member_sids'])})"
            )
            md.append("")
            for s in ax["member_sids"]:
                com = C[author].get(s, {})
                pri = sf(com.get("abst_value")).strip().replace(chr(10), "; ")[:120]
                md.append(f"- `{s}` [{JLAB.get(com.get('judgment'), '?')}] {pri}")
        md.append("")
    os.makedirs(GRP_DIR, exist_ok=True)
    _save_pickle(GRP, f"{GRP_DIR}/grp_{MODE}_{tag}.pkl")
    _save_pickle(out, f"{GRP_DIR}/raw_{MODE}_{tag}.pkl")  # 모델 원본 응답(디버그용)
    Path(f"{GRP_DIR}/report_{MODE}_{tag}.md").write_text(
        "\n".join(md), encoding="utf-8"
    )
    print(
        f"\n저장:\n  {GRP_DIR}/grp_{MODE}_{tag}.pkl\n  {GRP_DIR}/report_{MODE}_{tag}.md"
    )


def _meta_path():
    """현재 mode와 저자 선택에 대응하는 배치 메타데이터 pickle 경로를 반환한다."""
    tag = "all" if AUTHORS == "ALL" else "_".join(AUTHORS)
    return f"{GRP_DIR}/batch_meta_{MODE}_{tag}.pkl"


def sync():
    """대상 사례를 순차적으로 API에 요청하고 사례별 응답과 그룹 결과를 저장한다.

    개별 요청 또는 JSON 해석 실패는 빈 응답으로 기록하고 다음 사례를 처리한다.
    이 함수는 실제 유료 API 호출을 수행한다.
    """
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    C, clusters = load()
    targets = case_targets(clusters)
    print(f"★ SYNC {MODE} authors={AUTHORS} sig={prompt_sig()} cases={len(targets)}")
    out = {}
    for i, (author, sid) in enumerate(targets, 1):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "user", "content": _case_prompt(C[author].get(sid, {}))}
                ],
                seed=SEED,
            )
            out[f"{author}|{sid}"] = json.loads(resp.choices[0].message.content)
        except Exception as e:
            print(f"  [fail] {author}|{sid}: {e}")
            out[f"{author}|{sid}"] = {}
        if i % 10 == 0 or i == len(targets):
            print(f"  {i}/{len(targets)}")
    _write(C, clusters, out)


def submit():
    """사례별 JSONL 요청을 생성·업로드하고 24시간 처리 배치를 제출한다.

    배치 ID와 프롬프트 버전·서명을 메타데이터에 저장해 상태 조회와 수집에 사용한다.
    이 함수는 실제 유료 API 배치를 생성하며 호출마다 새로운 배치를 제출한다.
    """
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    C, clusters = load()
    os.makedirs(GRP_DIR, exist_ok=True)
    targets = case_targets(clusters)
    tag = "all" if AUTHORS == "ALL" else "_".join(AUTHORS)
    lines = [
        {
            "custom_id": f"{author}|{sid}",
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {
                "model": MODEL,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "user", "content": _case_prompt(C[author].get(sid, {}))}
                ],
                "seed": SEED,
            },
        }
        for author, sid in targets
    ]
    fpath = f"{GRP_DIR}/batch_input_{MODE}_{tag}.jsonl"
    with open(fpath, "w", encoding="utf-8") as f:
        for ln in lines:
            f.write(json.dumps(ln, ensure_ascii=False) + "\n")
    with open(fpath, "rb") as batch_file:
        up = client.files.create(file=batch_file, purpose="batch")
    b = client.batches.create(
        input_file_id=up.id, endpoint="/v1/chat/completions", completion_window="24h"
    )
    _save_pickle(
        {
            "batch_id": b.id,
            "mode": MODE,
            "authors": AUTHORS,
            "prompt_version": PROMPT_VERSION,
            "prompt_sig": prompt_sig(),
        },
        _meta_path(),
    )
    print(
        f"★ SUBMIT {MODE} authors={AUTHORS} cases={len(lines)} batch={b.id} sig={prompt_sig()}"
    )


def status():
    """저장된 배치 ID로 처리 상태, 요청 집계 및 결과·오류 파일 ID를 조회한다."""
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    b = client.batches.retrieve(_load_pickle(_meta_path())["batch_id"])
    print(f"{b.id}: {b.status} | {b.request_counts}")
    print(f"  output_file_id={b.output_file_id}  error_file_id={b.error_file_id}")


def _save_batch_errors(b, client):
    """배치 오류 JSONL을 저장하고 앞 3건의 오류를 출력한 뒤 경로를 반환한다.

    오류 파일 ID가 없으면 None을 반환한다.
    """
    if not b.error_file_id:
        return None
    tag = "all" if AUTHORS == "ALL" else "_".join(AUTHORS)
    path = f"{GRP_DIR}/batch_errors_{MODE}_{tag}.jsonl"
    content = client.files.content(b.error_file_id).text
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    rows = [json.loads(line) for line in content.splitlines() if line.strip()]
    print(f"  실패 응답 {len(rows)}건 저장: {path}")
    for row in rows[:3]:
        err = row.get("response", {}).get("body", {}).get("error", {})
        print(
            f"  [error] {row.get('custom_id', '?')}: "
            f"{err.get('code') or err.get('type') or 'unknown'} - {err.get('message', err)}"
        )
    if len(rows) > 3:
        print(f"  ... 나머지 {len(rows) - 3}건은 오류 파일 참고")
    return path


def collect():
    """완료된 배치의 성공 응답을 수집하고 원본·그룹·보고서 파일을 저장한다.

    현재 프롬프트 서명이 제출 시점과 다르면 알림을 출력한다. 미완료 배치는
    저장 없이 반환하고 성공 출력 파일이 없으면 SystemExit를 발생시킨다.
    해석할 수 없는 개별 응답은 건너뛰며 해당 사례는 병합 단계에서 미분류로 남는다.
    """
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    meta = _load_pickle(_meta_path())
    if meta.get("prompt_sig") != prompt_sig():
        print(
            f"  ⚠️ 배치 sig={meta.get('prompt_sig')} != 현재 sig={prompt_sig()} — submit 다시 권장"
        )
    b = client.batches.retrieve(meta["batch_id"])
    print(f"  batch {b.id}  status={b.status}  counts={b.request_counts}")
    if b.status != "completed":
        print(f"{b.id}: {b.status} (아직 완료 아님)")
        return
    _save_batch_errors(b, client)
    if not b.output_file_id:
        raise SystemExit(
            "성공한 요청이 없어 output_file_id가 없습니다. 위 오류 내용을 확인한 뒤 다시 submit하세요."
        )
    C, clusters = load()
    out = {}
    for line in client.files.content(b.output_file_id).text.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        try:
            out[row["custom_id"]] = json.loads(
                row["response"]["body"]["choices"][0]["message"]["content"]
            )
        except Exception:
            pass
    _write(C, clusters, out)


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "submit"
    if len(sys.argv) > 2:
        MODE = sys.argv[2]
    if len(sys.argv) > 3:
        AUTHORS = "ALL" if sys.argv[3].upper() == "ALL" else sys.argv[3].split(",")
    print(f"[mode={MODE}] [authors={AUTHORS}] step={step}")
    {"submit": submit, "status": status, "collect": collect, "sync": sync}[step]()
