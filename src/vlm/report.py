"""평가 결과 -> 발표용 그림 + 결과 표(마크다운).

입력: evaluate.py 출력 폴더 (QLoRA = --ft, zero-shot = --zs), teacher_stats.json
출력: outputs/report/fig_*.png, outputs/report/tables.md

    python -m src.vlm.report --ft outputs/eval/main8b --zs outputs/eval/zeroshot8b

색: 모델마다 고정 (같은 모델 = 모든 그림에서 같은 색). 기본 팔레트 1~3번 슬롯은 3색 전 쌍 색각이상 검증된 조합.
얼굴: H2(실제 인물 편집) 예시는 기본으로 강한 블러 — 위치(bbox)만 보여 준다.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter  # noqa: E402

FONT = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"
MODELS = ["legacy", "zeroshot", "qlora"]
MODEL_KR = {"legacy": "기존 ViT", "zeroshot": "Qwen3-VL zero-shot", "qlora": "Qwen3-VL QLoRA (본 연구)"}
MODEL_COLOR = {"legacy": "#257de0", "zeroshot": "#f47230", "qlora": "#00b894"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
COND_ORDER = ["raw", "jpeg90", "insta", "kakao", "screenshot", "multihop", "phoneedit"]
COND_KR = {"raw": "원본 PNG", "jpeg90": "JPEG 90", "insta": "인스타풍", "kakao": "메신저풍",
           "screenshot": "화면 캡처", "multihop": "캡처 후 메신저", "phoneedit": "보정앱 편집"}
FAKE_GROUPS = ["H1 Z-Image", "이전 프로젝트 Z-Image", "캡션 Z-Image", "캡션 klein", "상용 생성기", "최신 오픈 생성기",
               "julien 혼합", "H2 부분 편집"]
REAL_GROUPS = ["아카이브 real", "웹 사진 real", "julien real"]


def setup_font() -> None:
    if Path(FONT).exists():
        font_manager.fontManager.addfont(FONT)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
    plt.rcParams.update({"axes.unicode_minus": False, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
                         "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def group_of(r) -> str:
    if r["label"] == "real":
        return {"archive": "아카이브 real", "cc12m_real": "웹 사진 real"}.get(r["source"], "julien real")
    if r["source"] == "h2":
        return "H2 부분 편집"
    if r["source"] == "h1_zimage":
        return "H1 Z-Image"
    if r["source"] == "h1c_zimage":                 # real 웹 사진 캡션으로 만든 fake (v2 에서 추가)
        return "캡션 Z-Image"
    if r["source"] == "h1c_klein":
        return "캡션 klein"
    if r["source"] == "capstone":
        return "이전 프로젝트 Z-Image"
    if r["group"] == "treasure_commercial":
        return "상용 생성기"
    if r["group"] == "treasure_open":
        return "최신 오픈 생성기"
    return "julien 혼합"


def long_preds(ft: Path, zs: Path | None) -> pd.DataFrame:
    """(id, cond, model, p) 긴 형식. legacy/qlora 는 ft 폴더, zero-shot 은 zs 폴더."""
    a = pd.read_csv(ft / "predictions.csv")
    parts = [a.assign(model="qlora", p=a.p_vlm)]
    if a.p_legacy.notna().any():
        parts.append(a.assign(model="legacy", p=a.p_legacy))
    if zs and (zs / "predictions.csv").exists():
        b = pd.read_csv(zs / "predictions.csv")
        parts.append(b.assign(model="zeroshot", p=b.p_vlm))
    d = pd.concat(parts, ignore_index=True).drop(columns=["p_vlm", "p_legacy"])
    d["grp"] = d.apply(group_of, axis=1)
    d["ai"] = d.p >= 0.5
    return d


def rate_table(d: pd.DataFrame, cond: str) -> pd.DataFrame:
    g = d[d.cond == cond].groupby(["grp", "model"]).agg(rate=("ai", "mean"), n=("ai", "size")).reset_index()
    return g


# ---------------------------------------------------------------- 그림
def bar_groups(ax, tab: pd.DataFrame, groups: list[str], title: str, note: str) -> None:
    models = [m for m in MODELS if m in set(tab.model)]
    groups = [g for g in groups if g in set(tab.grp)]
    h = 0.8 / max(1, len(models))
    for k, m in enumerate(models):
        for i, g in enumerate(groups):
            row = tab[(tab.grp == g) & (tab.model == m)]
            if row.empty:
                continue
            v, n = float(row.rate.iloc[0]) * 100, int(row.n.iloc[0])
            y = i + (k - (len(models) - 1) / 2) * h
            ax.barh(y, v, height=h * 0.86, color=MODEL_COLOR[m], label=MODEL_KR[m] if i == 0 else None)
            ax.text(v + 1, y, f"{v:.0f}%", va="center", fontsize=8, color=TEXT)
    ns = {g: int(tab[tab.grp == g].n.max()) for g in groups}
    ax.set_yticks(range(len(groups)), [f"{g}  (n={ns[g]})" for g in groups])
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=11, color=TEXT, pad=18)
    ax.text(0, 1.01, note, transform=ax.transAxes, fontsize=8, color=TEXT2, va="bottom")


def fig_headline(d: pd.DataFrame, out: Path, cond: str = "jpeg90") -> None:
    tab = rate_table(d, cond)
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 7.2), gridspec_kw={"height_ratios": [len(FAKE_GROUPS), len(REAL_GROUPS) + 0.6]})
    bar_groups(axes[0], tab, FAKE_GROUPS, "AI 이미지를 AI로 판정한 비율 (높을수록 좋음)",
               "모두 학습에 쓰지 않은 생성기 · H2 는 학습에 없는 인물")
    bar_groups(axes[1], tab, REAL_GROUPS, "실제 사진을 AI로 오판한 비율 (낮을수록 좋음)", "학습에 쓰지 않은 사진")
    axes[0].legend(loc="lower right", frameon=False, fontsize=8)
    fig.suptitle(f"테스트 결과 — 조건: {COND_KR[cond]}, 기준 P(AI) ≥ 0.5", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_robust(d: pd.DataFrame, out: Path) -> pd.DataFrame:
    conds = [c for c in COND_ORDER if c in set(d.cond)]
    rows = []
    for (m, c), g in d.groupby(["model", "cond"]):
        per = g.groupby(["label", "grp"]).ai.mean().reset_index()       # 그룹 평균(큰 세트가 지배하지 않게)
        rows.append({"model": m, "cond": c, "tpr": per[per.label == "fake"].ai.mean(),
                     "fpr": per[per.label == "real"].ai.mean()})
    r = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
    for ax, col, title in ((axes[0], "tpr", "AI 이미지 탐지율 (그룹 평균, 높을수록 좋음)"),
                           (axes[1], "fpr", "실제 사진 오판율 (그룹 평균, 낮을수록 좋음)")):
        for m in MODELS:
            s = r[r.model == m].set_index("cond").reindex(conds)[col] * 100
            if s.notna().any():
                # 평가하지 않은 조건은 NaN 그대로 -> 선이 끊김 (빈 조건을 가로질러 이어 그리면 값이 있는 것처럼 보임)
                ax.plot(range(len(conds)), s.values, "-o", color=MODEL_COLOR[m], lw=2, ms=6, label=MODEL_KR[m])
                x = [i for i, c in enumerate(conds) if not np.isnan(s[c])]
                ax.text(x[-1] + 0.12, s.dropna().values[-1], f"{s.dropna().values[-1]:.0f}%", fontsize=8,
                        va="center", color=TEXT)
        ax.set_xticks(range(len(conds)), [COND_KR[c] for c in conds], rotation=20)
        ax.set_ylim(0, 100)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontsize=10.5)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return r


def fig_gen_auc(ft: Path, zs: Path | None, out: Path, cond: str = "jpeg90") -> pd.DataFrame:
    a = pd.read_csv(ft / "auc.csv")
    a["model"] = a.model.map({"p_vlm": "qlora", "p_legacy": "legacy"})
    parts = [a]
    if zs and (zs / "auc.csv").exists():
        b = pd.read_csv(zs / "auc.csv")
        parts.append(b[b.model == "p_vlm"].assign(model="zeroshot"))
    a = pd.concat(parts)
    a = a[a.cond == cond]
    views = [v for v in ("crop", "full") if v in set(a.view)]
    fig, axes = plt.subplots(1, len(views), figsize=(6 * len(views), 0.42 * a.generator.nunique() + 1.6), squeeze=False)
    for ax, v in zip(axes[0], views):
        s = a[a.view == v]
        gens = s[s.model == "qlora"].sort_values("auc", ascending=False).generator.tolist() or sorted(s.generator.unique())
        models = [m for m in MODELS if m in set(s.model)]
        h = 0.8 / len(models)
        for k, m in enumerate(models):
            for i, gname in enumerate(gens):
                row = s[(s.model == m) & (s.generator == gname)]
                if row.empty:
                    continue
                ax.barh(i + (k - (len(models) - 1) / 2) * h, float(row.auc.iloc[0]), height=h * 0.86,
                        color=MODEL_COLOR[m], label=MODEL_KR[m] if i == 0 else None)
        ax.set_yticks(range(len(gens)), gens, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.0)
        ax.axvline(0.5, color=TEXT2, lw=0.8, ls="--")
        ax.xaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title(f"생성기별 AUC — {'얼굴 크롭' if v == 'crop' else '전체 장면'} ({COND_KR[cond]})", loc="left", fontsize=10.5)
    hs, ls = axes[0][0].get_legend_handles_labels()
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.legend(hs, ls, loc="lower center", ncol=len(hs), frameon=False, fontsize=8.5)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return a


def selective_curve(p: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    o = np.argsort(-np.abs(p - 0.5))
    correct = ((p[o] >= 0.5) == y[o]).astype(float)
    k = np.arange(1, len(p) + 1)
    return k / len(p), np.cumsum(correct) / k


def fig_selective(d: pd.DataFrame, bands: dict, out: Path, cond: str = "jpeg90") -> dict:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    res = {}
    for m in MODELS:
        g = d[(d.cond == cond) & (d.model == m)]
        if g.empty:
            continue
        p, y = g.p.values.astype(float), (g.label == "fake").values
        cov, acc = selective_curve(p, y)
        ax.plot(cov * 100, acc * 100, color=MODEL_COLOR[m], lw=2, label=MODEL_KR[m])
        if m in bands:
            lo, hi = bands[m]
            ans = (p < lo) | (p > hi)
            if ans.any():
                c, a_ = ans.mean() * 100, ((p[ans] >= 0.5) == y[ans]).mean() * 100
                ax.plot([c], [a_], "o", ms=9, color=MODEL_COLOR[m], mec="white", mew=2)
                ax.annotate(f"보류 구간 {lo:.2f}~{hi:.2f}\n답함 {c:.0f}% · 정확도 {a_:.0f}%", (c, a_),
                            textcoords="offset points", xytext=(8, -28), fontsize=8, color=TEXT)
                res[m] = {"band": [lo, hi], "coverage": c / 100, "selective_acc": a_ / 100}
        res.setdefault(m, {})["acc_all"] = float(acc[-1])
    ax.set_xlabel("답한 비율 (%) — 확신이 큰 순서")
    ax.set_ylabel("답한 것의 정확도 (%)")
    ax.set_xlim(0, 100)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_title("판단 보류: 확신 없는 것을 보류하면 정확도가 오른다", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return res


def fig_teacher(stats_path: Path, out: Path) -> dict | None:
    if not stats_path.exists():
        return None
    st = json.loads(stats_path.read_text(encoding="utf-8"))
    from src.vlm.teacher_checklist import CATS
    cats = list(st["categories"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [3, 1.3]})
    ax = axes[0]
    x = np.arange(len(cats))
    fy = [st["categories"][c]["fake_yes"] * 100 for c in cats]
    ry = [st["categories"][c]["real_yes"] * 100 for c in cats]
    ax.bar(x - 0.2, fy, 0.38, color="#6a4ce2", label="AI 이미지에서 '결함 있음'")
    ax.bar(x + 0.2, ry, 0.38, color="#9c9c9c", label="실제 사진에서 '결함 있음' (= teacher 환각)")
    for i, c in enumerate(cats):
        if st["categories"][c]["keep"]:
            ax.text(i, max(fy[i], ry[i]) + 1.5, "채택", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(x, [CATS[c][0] for c in cats], fontsize=9)
    ax.set_ylabel("'예' 응답 비율 (%)")
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title(f"teacher 체크리스트 항목 신뢰도 (fake {st['n_fake']} · real {st['n_real']}장)", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    if st.get("leading_real_yes_any") is not None:
        neu = st.get("neutral_real_yes_any_same_imgs", st.get("neutral_real_yes_any")) or 0
        vals = [neu * 100, st["leading_real_yes_any"] * 100]
        ax.bar([0, 1], vals, 0.6, color=["#9c9c9c", "#ec4647"])
        for i, v in enumerate(vals):
            ax.text(i, v + 1.5, f"{v:.0f}%", ha="center", fontsize=9)
        ax.set_xticks([0, 1], ["중립 질문", "유도 질문\n('AI 생성 이미지다')"], fontsize=9)
        ax.set_ylim(0, max(vals) * 1.25 + 5)
        ax.set_title(f"실제 사진에 결함을 '찾아낸' 비율\n(같은 사진 {st.get('leading_paired_n', '?')}장)", loc="left", fontsize=10)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    else:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return st


def fig_h2_examples(ft: Path, pool: Path, out: Path, n: int = 8, blur: bool = True) -> None:
    f = ft / "explanations.jsonl"
    if not f.exists():
        return
    e = pd.read_json(f, lines=True)
    e = e[(e.kind == "h2") & e.parsed]
    if e.empty:
        return
    p = pd.read_csv(pool).set_index("id")
    e = e.sort_values("iou", ascending=False)
    pick = pd.concat([e.head(n // 2), e.tail(n - n // 2)]).drop_duplicates("id")
    tiles = []
    for _, r in pick.iterrows():
        im = Image.open(r.file).convert("RGB").resize((256, 256))
        if blur:
            im = im.filter(ImageFilter.GaussianBlur(9))
        d = ImageDraw.Draw(im)
        gt = json.loads(p.loc[r.id, "bbox"])
        d.rectangle([v * 256 / 1000 for v in gt], outline=(255, 255, 255), width=3)
        try:
            from src.vlm.evaluate import norm_evidence, parse_json, valid_box
            for ev in norm_evidence((parse_json(r.raw) or {}).get("근거")):
                if isinstance(ev, dict) and valid_box(ev.get("위치")):
                    d.rectangle([v * 256 / 1000 for v in ev["위치"]], outline=(236, 70, 71), width=3)
        except Exception:
            pass
        tiles.append((im, f"정답 {p.loc[r.id, 'region_kr']} / 예측 {','.join(map(str, r.regions or [])) or '-'}\nIoU {r.iou:.2f}"))
    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 2.75), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (im, t) in zip(axes.ravel(), tiles):
        ax.imshow(im)
        ax.set_title(t, fontsize=8)
    fig.suptitle("H2 부분 편집 위치 찾기 — 흰색: 정답 마스크, 빨강: 모델 예측 (얼굴은 블러)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 표
def md_table(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False, floatfmt=".3f")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ft", type=Path, required=True)
    ap.add_argument("--zs", type=Path, default=None)
    ap.add_argument("--pool", type=Path, default=Path("data/manifests/pool.csv"))
    ap.add_argument("--teacher-stats", type=Path, default=Path("data/manifests/teacher_stats.json"))
    ap.add_argument("--out", type=Path, default=Path("outputs/report"))
    ap.add_argument("--no-blur", action="store_true")
    args = ap.parse_args()
    setup_font()
    args.out.mkdir(parents=True, exist_ok=True)

    d = long_preds(args.ft, args.zs)
    mft = json.loads((args.ft / "metrics.json").read_text(encoding="utf-8"))
    mzs = json.loads((args.zs / "metrics.json").read_text(encoding="utf-8")) if args.zs and (args.zs / "metrics.json").exists() else {}
    bands = {"qlora": mft["abstain_band"]}
    if mzs:
        bands["zeroshot"] = mzs["abstain_band"]

    fig_headline(d, args.out / "fig_headline_jpeg90.png", "jpeg90")
    if "raw" in set(d.cond):
        fig_headline(d, args.out / "fig_headline_raw.png", "raw")
    rob = fig_robust(d, args.out / "fig_robustness.png")
    auc = fig_gen_auc(args.ft, args.zs, args.out / "fig_generator_auc.png")
    sel = fig_selective(d, bands, args.out / "fig_selective.png")
    st = fig_teacher(args.teacher_stats, args.out / "fig_teacher.png")
    if args.pool.exists():
        fig_h2_examples(args.ft, args.pool, args.out / "fig_h2_examples.png", blur=not args.no_blur)

    md = ["# 결과 표 (자동 생성: src/vlm/report.py)\n"]
    t = rate_table(d, "jpeg90").pivot_table(index="grp", columns="model", values="rate").reindex(FAKE_GROUPS + REAL_GROUPS)
    t = t[[m for m in MODELS if m in t.columns]]
    t = (t * 100).round(1).rename(columns=MODEL_KR).dropna(how="all").reset_index().rename(columns={"grp": "세트"})
    md += ["## 1. 세트별 AI 판정률 (%, JPEG 90) — fake 세트는 높을수록, real 세트는 낮을수록 좋음\n", md_table(t), ""]
    rob = rob.assign(_m=rob.model.map(MODELS.index), _c=rob.cond.map(COND_ORDER.index)).sort_values(["_m", "_c"])
    rr = rob.assign(조건=rob.cond.map(COND_KR), 모델=rob.model.map(MODEL_KR), 탐지율=(rob.tpr * 100).round(1),
                    오판율=(rob.fpr * 100).round(1))[["모델", "조건", "탐지율", "오판율"]]
    md += ["## 2. 세탁 조건별 (그룹 평균 %)\n", md_table(rr), ""]
    aa = auc.assign(모델=auc.model.map(MODEL_KR)).pivot_table(index=["view", "generator"], columns="모델", values="auc").round(3).reset_index()
    md += ["## 3. 생성기별 AUC (JPEG 90)\n", md_table(aa), ""]
    md += ["## 4. 판단 보류 (test, JPEG 90)\n", "```json", json.dumps(sel, ensure_ascii=False, indent=1), "```", ""]
    ex = pd.DataFrame([{"모델": MODEL_KR["zeroshot"], **mzs.get("explain", {})}, {"모델": MODEL_KR["qlora"], **mft.get("explain", {})}])
    md += ["## 5. 설명 품질\n", md_table(ex), ""]
    md += ["## 6. 전체 AUC\n", "```json", json.dumps({"qlora": {k: v for k, v in mft.items() if k.startswith("auc") or k == "val_auc"},
                                                     "zeroshot": {k: v for k, v in mzs.items() if k.startswith("auc") or k == "val_auc"}},
                                                    ensure_ascii=False, indent=1), "```", ""]
    if st:
        md += ["## 7. teacher 항목 신뢰도\n", "```json", json.dumps(st, ensure_ascii=False, indent=1), "```"]
    (args.out / "tables.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:8]))
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
