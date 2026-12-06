"""QLoRA 버전 비교 (v1 -> v2 -> v3) — 같은 테스트 이미지에서 세트별 판정률·생성기별 AUC·세탁 조건별 성능.

각 버전은 여러 평가 폴더를 '+' 로 묶을 수 있다 (v1 은 본 평가 + 나중에 추가한 캡션 세트 진단 평가).
같은 (id, 조건) 이 여러 폴더에 있으면 앞의 것을 쓴다. 비교는 모든 QLoRA 버전에 공통으로 있는 이미지로만 한다.

    python -m src.vlm.report_compare \
        --runs v1=outputs/eval/main8b+outputs/eval/diag_v1_caption+outputs/eval/diag_v1_caption_zimage \
               v2=outputs/eval/v2 v3=outputs/eval/v3 \
        --zs outputs/eval/zeroshot8b+outputs/eval/zeroshot8b_caption --out outputs/report_compare

색: 모델(버전)마다 고정. 기본 팔레트 순서대로 zero-shot=주황(2), v1=청록(3, 다른 그림의 'QLoRA'와 같은 색),
v2=노랑(4), v3=자홍(5), v4=초록(6) — 기본 팔레트의 고정 순서(인접 쌍 색각이상 검증). 대비가 낮은 색이라 막대마다 값 라벨을 붙인다.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.vlm.report import (COND_KR, COND_ORDER, FAKE_GROUPS, GRID, REAL_GROUPS, TEXT, TEXT2, group_of, md_table,
                            plt, setup_font)

COLORS = {"zeroshot": "#f47230", "v1": "#00b894", "v2": "#f2a600", "v3": "#ee7fac", "v4": "#008a17", "v5": "#6a4ce2", "v6": "#ec4647",
          "v7": "#1f6fd1", "v8": "#0b3d91"}
NAMES = {"zeroshot": "Qwen3-VL zero-shot", "v1": "QLoRA v1 (템플릿 fake)", "v2": "QLoRA v2 (+캡션 fake)",
         "v3": "QLoRA v3 (+생성기 다양화·VAE 쌍)", "v4": "QLoRA v4 (v3에서 VAE 쌍 제외)",
         "v5": "QLoRA v5 (v4 + 보정 필터 증강)", "v6": "QLoRA v6 (v4 + 구세대 상용 3종)",
         "v7": "QLoRA v7 (v6 + OpenFake·어려운 예제)", "v8": "QLoRA v8 (v7 + 부분 편집 보강)"}


def load_run(spec: str) -> pd.DataFrame:
    parts = [pd.read_csv(Path(p) / "predictions.csv") for p in spec.split("+") if (Path(p) / "predictions.csv").exists()]
    if not parts:
        return pd.DataFrame()
    d = pd.concat(parts, ignore_index=True).drop_duplicates(["id", "cond"], keep="first")
    d["grp"] = d.apply(group_of, axis=1)
    d["ai"] = d.p_vlm >= 0.5
    return d


def grouped_bars(ax, tab: pd.DataFrame, models: list[str], groups: list[str], title: str) -> None:
    groups = [g for g in groups if g in set(tab.grp)]
    h = 0.84 / max(1, len(models))
    for k, m in enumerate(models):
        for i, g in enumerate(groups):
            row = tab[(tab.grp == g) & (tab.model == m)]
            if row.empty:
                continue
            v = float(row.rate.iloc[0]) * 100
            y = i + (k - (len(models) - 1) / 2) * h
            ax.barh(y, v, height=h * 0.86, color=COLORS[m], label=NAMES[m] if i == 0 else None)
            ax.text(v + 1, y, f"{v:.0f}%", va="center", fontsize=7.5, color=TEXT)
    ns = {g: int(tab[(tab.grp == g) & (tab.model != "zeroshot")].n.max()) for g in groups}
    ax.set_yticks(range(len(groups)), [f"{g}  (n={ns[g]})" for g in groups])
    ax.invert_yaxis()
    ax.set_xlim(0, 110)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)


def ensemble_table(zs: pd.DataFrame, runs: dict, names: list[str]) -> pd.DataFrame:
    """zero-shot 과 각 QLoRA 버전의 P(AI) 단순 평균. 같은 이미지·같은 조건(JPEG 90)끼리만 짝짓는다."""
    from sklearn.metrics import roc_auc_score
    z = zs[zs.cond == "jpeg90"][["id", "label", "grp", "p_vlm"]].rename(columns={"p_vlm": "p_zs"})
    rows = []
    for n in names:
        m = z.merge(runs[n][runs[n].cond == "jpeg90"][["id", "p_vlm"]], on="id")
        if m.label.nunique() < 2:
            continue
        m["p_ens"] = (m.p_zs + m.p_vlm) / 2
        y = (m.label == "fake").astype(int)
        row = {"QLoRA": n, "n": len(m)}
        for col, nm in (("p_zs", "zero-shot"), ("p_vlm", "QLoRA"), ("p_ens", "평균")):
            per = m.assign(ai=m[col] >= 0.5).groupby(["label", "grp"]).ai.mean().reset_index()
            row[f"AUC {nm}"] = round(float(roc_auc_score(y, m[col])), 3)
            row[f"탐지율 {nm}"] = round(float(per[per.label == "fake"].ai.mean()) * 100, 1)
            row[f"오판율 {nm}"] = round(float(per[per.label == "real"].ai.mean()) * 100, 1)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="이름=폴더[+폴더...]")
    ap.add_argument("--zs", default=None)
    ap.add_argument("--out", type=Path, default=Path("outputs/report_compare"))
    args = ap.parse_args()
    setup_font()
    args.out.mkdir(parents=True, exist_ok=True)

    runs = {}
    for r in args.runs:
        name, spec = r.split("=", 1)
        d = load_run(spec)
        if not d.empty:
            runs[name] = d
    names = list(runs)
    # 공통 이미지 (조건별)
    key = lambda d: set(zip(d.id, d.cond))  # noqa: E731
    common = set.intersection(*[key(d) for d in runs.values()])
    runs = {n: d[[k in common for k in zip(d.id, d.cond)]] for n, d in runs.items()}
    zs = load_run(args.zs) if args.zs else pd.DataFrame()
    if not zs.empty:
        zs = zs[[k in common for k in zip(zs.id, zs.cond)]]
    models = (["zeroshot"] if not zs.empty else []) + names
    alld = pd.concat([d.assign(model=n) for n, d in {**({"zeroshot": zs} if not zs.empty else {}), **runs}.items()])

    # 1) 세트 그룹별 AI 판정률 (JPEG 90)
    t = alld[alld.cond == "jpeg90"].groupby(["grp", "model"]).agg(rate=("ai", "mean"), n=("ai", "size")).reset_index()
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 9.6), gridspec_kw={"height_ratios": [2.6, 1]})
    grouped_bars(axes[0], t, models, FAKE_GROUPS, "AI 이미지를 AI로 판정한 비율 (높을수록 좋음)")
    grouped_bars(axes[1], t, models, REAL_GROUPS, "실제 사진을 AI로 오판한 비율 (낮을수록 좋음)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("QLoRA 버전 비교 — 같은 테스트 이미지, JPEG 90, 기준 P(AI) ≥ 0.5  (zero-shot 은 세트당 일부만 평가)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(args.out / "fig_versions_jpeg90.png", bbox_inches="tight")
    plt.close(fig)

    # 2) 생성기별 AUC (JPEG 90, 같은 뷰의 real 전체와 비교)
    from sklearn.metrics import roc_auc_score
    rows = []
    for m in models:
        d = alld[(alld.model == m) & (alld.cond == "jpeg90")]
        for view, g in d.groupby("view"):
            reals = g[g.label == "real"]
            for gen, gf in g[g.label == "fake"].groupby("generator"):
                x = pd.concat([gf, reals])
                if x.label.nunique() == 2 and len(gf) >= 8:
                    rows.append({"model": m, "view": view, "generator": gen, "n": len(gf),
                                 "auc": roc_auc_score((x.label == "fake").astype(int), x.p_vlm)})
    auc = pd.DataFrame(rows)

    # 3) 세탁 조건별 (그룹 평균) — 모든 조건에 있는 그룹만 (캡션 세트는 v1 진단에서 JPEG 90 만 평가 ->
    #    섞으면 JPEG 90 만 다른 그룹 구성이 돼 꺾인 것처럼 보임)
    qa = alld[alld.model != "zeroshot"]
    all_conds = set(qa.cond)
    grp_ok = sorted(g for g, d in qa.groupby("grp") if set(d.cond) == all_conds)
    grp_out = sorted(set(qa.grp) - set(grp_ok))
    rob = []
    for (m, c), g in alld[alld.grp.isin(grp_ok)].groupby(["model", "cond"]):
        per = g.groupby(["label", "grp"]).ai.mean().reset_index()
        rob.append({"model": m, "cond": c, "tpr": per[per.label == "fake"].ai.mean(), "fpr": per[per.label == "real"].ai.mean()})
    rob = pd.DataFrame(rob)
    conds = [c for c in COND_ORDER if c in set(rob.cond)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True)
    for ax, col, title in ((axes[0], "tpr", "AI 이미지 탐지율 (그룹 평균)"), (axes[1], "fpr", "실제 사진 오판율 (그룹 평균)")):
        ends = []
        for m in models:
            s = rob[rob.model == m].set_index("cond").reindex(conds)[col] * 100
            if s.notna().any():
                ax.plot(range(len(conds)), s.values, "-o", color=COLORS[m], lw=2, ms=6, label=NAMES[m])
                x = [i for i, c in enumerate(conds) if not np.isnan(s[c])]
                ends.append((x[-1], float(s.dropna().values[-1])))
        # 끝 값 라벨: 같은 x 에서 끝나는 선끼리 최소 4.5%p 간격으로 밀어 겹치지 않게 (값은 그대로 표기)
        for xe in {e[0] for e in ends}:
            prev = -1e9
            for v in sorted(e[1] for e in ends if e[0] == xe):
                y = max(v, prev + 4.5)
                ax.text(xe + 0.12, y, f"{v:.0f}%", fontsize=8, va="center", color=TEXT)
                prev = y
        ax.set_xticks(range(len(conds)), [COND_KR[c] for c in conds], rotation=20)
        ax.set_ylim(0, 100)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontsize=10.5)
    # 범례는 그림 아래 한 줄 (탐지율 선을 가리지 않게)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=8.5, loc="lower center", ncol=len(lab), bbox_to_anchor=(0.5, -0.02))
    note = f"제외 그룹(일부 조건만 평가): {', '.join(grp_out)}" if grp_out else ""
    fig.suptitle(f"세탁·편집 조건별 비교 — 같은 이미지, 기준 P(AI) ≥ 0.5. {note}", x=0.01, ha="left", fontsize=9.5, color=TEXT2)
    fig.tight_layout(rect=[0, 0.06, 1, 0.97])
    fig.savefig(args.out / "fig_versions_robustness.png", bbox_inches="tight")
    plt.close(fig)

    md = ["# QLoRA 버전 비교 (자동 생성: src/vlm/report_compare.py)\n",
          f"공통 이미지·조건 쌍 {len(common)}개 기준. zero-shot 은 그중 평가한 것만.\n"]
    tt = t.pivot_table(index="grp", columns="model", values="rate").reindex(FAKE_GROUPS + REAL_GROUPS)
    tt = (tt[[m for m in models if m in tt.columns]] * 100).round(1).dropna(how="all").reset_index().rename(columns={"grp": "세트"})
    md += ["## 1. 세트별 AI 판정률 (%, JPEG 90)\n", md_table(tt), ""]
    if not auc.empty:
        aa = auc.pivot_table(index=["view", "generator"], columns="model", values="auc").round(3)
        aa = aa[[m for m in models if m in aa.columns]].reset_index()
        md += ["## 2. 생성기별 AUC (JPEG 90)\n", md_table(aa), ""]
    rr = rob.assign(tpr=(rob.tpr * 100).round(1), fpr=(rob.fpr * 100).round(1)).pivot_table(
        index="cond", columns="model", values=["tpr", "fpr"]).reindex(conds)
    md += ["## 3. 세탁 조건별 탐지율(tpr)·오판율(fpr), 그룹 평균 %\n",
           f"모든 조건에 있는 그룹만 평균. 제외: {', '.join(grp_out) if grp_out else '없음'}\n", rr.to_markdown(), ""]
    if not zs.empty:
        ens = ensemble_table(zs, runs, names)
        if not ens.empty:
            md += ["## 4. zero-shot 과 확률 평균 (JPEG 90, zero-shot 이 평가한 이미지만)\n",
                   "두 모델이 서로 다른 이미지를 잡는지 보는 분석. 탐지율·오판율은 그룹 평균 %, 기준 0.5.\n",
                   md_table(ens), ""]
    metrics = {}
    for r in args.runs:
        name, spec = r.split("=", 1)
        mp = Path(spec.split("+")[0]) / "metrics.json"
        if mp.exists():
            metrics[name] = {k: v for k, v in json.loads(mp.read_text(encoding="utf-8")).items() if k != "tag"}
    md += ["## 5. 각 버전 metrics.json (보류 구간·설명 품질·전체 AUC)\n", "```json",
           json.dumps(metrics, ensure_ascii=False, indent=1), "```"]
    (args.out / "tables.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:6]))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
