"""绘制数学 LightRAG 工作流（优化布局版）"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.font_manager import FontProperties

FONT_PATH = "/home/beau/lightrag/math_rag/NotoSansCJKsc-Regular.otf"
fp = FontProperties(fname=FONT_PATH)
fp_bold = FontProperties(fname=FONT_PATH, weight="bold")

C_BG = "#f8fafc"
C_TITLE = "#0f172a"
C_TEXT = "#334155"
C_ARROW = "#475569"
C_LANE = "#e2e8f0"

C_OFF = ("#dbeafe", "#2563eb")
C_OFF_KG = ("#dcfce7", "#16a34a")
C_OFF_VEC = ("#fef3c7", "#d97706")
C_ON = ("#fce7f3", "#db2777")
C_REC = ("#ede9fe", "#7c3aed")

fig, ax = plt.subplots(figsize=(19, 12))
fig.patch.set_facecolor(C_BG)
ax.set_xlim(0, 19)
ax.set_ylim(0, 12)
ax.axis("off")


def lane(x, y, w, h, label):
    p = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.12,rounding_size=0.18",
        facecolor=C_LANE,
        edgecolor="none",
        alpha=0.28,
        zorder=0,
    )
    ax.add_patch(p)
    ax.text(
        x + 0.25,
        y + h - 0.3,
        label,
        ha="left",
        va="center",
        fontsize=12,
        fontproperties=fp_bold,
        color=C_TEXT,
        zorder=3,
    )


def box(x, y, w, h, text, color_pair, bold=False, fs=11):
    fc, ec = color_pair
    p = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.10,rounding_size=0.16",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.8,
        zorder=2,
    )
    ax.add_patch(p)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        fontproperties=(fp_bold if bold else fp),
        color="#111827",
        zorder=3,
    )


def arr(x1, y1, x2, y2, lw=1.8):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=C_ARROW, lw=lw),
        zorder=1,
    )


ax.text(
    9.5,
    11.5,
    "数学 LightRAG 实际工作流（结构优化版）",
    ha="center",
    va="center",
    fontsize=22,
    fontproperties=fp_bold,
    color=C_TITLE,
)

# 三层：离线 -> 产物交互层 -> 在线
lane(0.6, 8.0, 17.8, 2.8, "离线构建")
lane(0.6, 5.9, 17.8, 1.7, "离线产物（驱动在线查询）")
lane(0.6, 1.0, 17.8, 4.5, "在线查询（实时多路召回）")

# ---------- 离线构建 ----------
box(1.0, 9.0, 2.5, 1.1, "文档输入", C_OFF, bold=True)
box(4.0, 9.0, 2.6, 1.1, "大分块", C_OFF, bold=True)
box(7.1, 9.0, 3.0, 1.1, "知识图谱抽取", C_OFF_KG, bold=True)
box(10.6, 9.0, 2.7, 1.1, "实体消岐", C_OFF_KG, bold=True)
box(4.0, 8.05, 2.6, 0.75, "小分块", C_OFF_VEC)
box(7.1, 8.05, 3.0, 0.75, "向量库构建", C_OFF_VEC)
box(10.6, 8.05, 2.7, 0.75, "small2big映射构建", C_OFF_VEC, fs=10)

arr(3.5, 9.55, 4.0, 9.55)
arr(6.6, 9.55, 7.1, 9.55)
arr(10.1, 9.55, 10.6, 9.55)
arr(5.3, 9.0, 5.3, 8.82)
arr(6.6, 8.42, 7.1, 8.42)
arr(10.1, 8.42, 10.6, 8.42)

# ---------- 产物交互层 ----------
box(12.9, 8.95, 2.7, 1.0, "KG存储", C_OFF_KG, bold=True)
box(12.9, 7.95, 2.7, 0.8, "向量索引存储", C_OFF_VEC)
box(16.0, 7.95, 2.1, 0.8, "small2big映射", C_OFF_VEC, fs=10)

arr(13.3, 9.55, 12.9, 9.55)
arr(13.3, 8.42, 12.9, 8.35)
arr(13.3, 8.42, 16.0, 8.35)

# ---------- 在线查询 ----------
box(1.0, 3.9, 2.8, 1.2, "用户问题", C_ON, bold=True)
box(4.2, 3.9, 3.0, 1.2, "查询理解", C_ON, bold=True)

box(8.0, 4.55, 2.8, 0.95, "知识图谱检索", C_REC, bold=True)
box(8.0, 3.30, 2.8, 0.95, "向量数据库召回", C_REC, bold=True, fs=10)
box(11.2, 3.30, 2.3, 0.95, "BM25召回", C_REC, bold=True)
box(14.0, 3.30, 2.1, 0.95, "RRF融合", C_REC, bold=True)

box(11.2, 2.10, 3.4, 0.9, "多路召回融合", C_REC, bold=True)
box(8.0, 2.10, 2.8, 0.9, "small2big扩展", C_REC)
box(14.9, 2.10, 2.0, 0.9, "Reranker", C_REC)
box(17.2, 2.10, 1.2, 0.9, "上下文组装", C_REC, fs=10)

box(6.6, 0.95, 5.4, 0.9, "数学回答生成", C_ON, bold=True, fs=12)
box(12.5, 0.95, 5.0, 0.9, "答案输出", C_ON, bold=True, fs=12)

arr(3.8, 4.5, 4.2, 4.5)
arr(7.2, 4.9, 8.0, 5.0)
arr(7.2, 4.4, 8.0, 3.8)
arr(10.8, 3.8, 11.2, 3.8)
arr(13.5, 3.8, 14.0, 3.8)
arr(10.8, 5.0, 12.8, 2.95)
arr(15.0, 3.30, 13.0, 3.0)

arr(14.6, 2.55, 14.9, 2.55)
arr(16.9, 2.55, 17.2, 2.55)
arr(10.8, 2.55, 11.2, 2.55)
arr(13.0, 2.10, 9.4, 3.0)
arr(17.8, 2.10, 11.9, 1.85)
arr(12.0, 1.40, 12.5, 1.40)

# ---------- 离线->在线互动箭头（关键） ----------
arr(14.25, 7.95, 9.4, 5.50)   # KG存储 -> 知识图谱检索
arr(14.25, 7.95, 9.4, 4.25)   # 向量索引 -> 向量检索
arr(17.05, 7.95, 9.4, 3.00)   # small2big映射 -> small2big扩展

ax.text(
    14.8,
    6.5,
    "离线构建产物\n实时服务在线查询",
    ha="center",
    va="center",
    fontsize=10,
    fontproperties=fp_bold,
    color=C_TEXT,
)

out_path = "/home/beau/lightrag/math_rag/math_lightrag_flowchart.png"
fig.savefig(out_path, dpi=240, bbox_inches="tight", facecolor=C_BG)
plt.close(fig)
print(f"Saved to {out_path}")
"""绘制数学 LightRAG 实际工作流（模块级）"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.font_manager import FontProperties

FONT_PATH = "/home/beau/lightrag/math_rag/NotoSansCJKsc-Regular.otf"
fp = FontProperties(fname=FONT_PATH)
fp_bold = FontProperties(fname=FONT_PATH, weight="bold")

C_BG = "#f8fafc"
C_TITLE = "#0f172a"
C_GROUP = "#e2e8f0"
C_ARROW = "#334155"

C_A = ("#dbeafe", "#2563eb")
C_B = ("#dcfce7", "#16a34a")
C_C = ("#fef3c7", "#d97706")
C_D = ("#fce7f3", "#db2777")
C_E = ("#ede9fe", "#7c3aed")

fig, ax = plt.subplots(figsize=(18, 13))
fig.patch.set_facecolor(C_BG)
ax.set_xlim(0, 18)
ax.set_ylim(0, 13)
ax.axis("off")


def draw_box(x, y, w, h, text, color_pair, bold=False, fontsize=12):
    fc, ec = color_pair
    box = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.12,rounding_size=0.18",
        facecolor=fc,
        edgecolor=ec,
        linewidth=2.0,
        zorder=2,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontproperties=(fp_bold if bold else fp),
        color="#111827",
        zorder=3,
    )


def arrow(x1, y1, x2, y2, lw=1.8):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=C_ARROW, lw=lw),
        zorder=1,
    )


def group_bg(x, y, w, h, label):
    box = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.1,rounding_size=0.2",
        facecolor=C_GROUP,
        edgecolor="none",
        alpha=0.25,
        zorder=0,
    )
    ax.add_patch(box)
    ax.text(
        x + 0.2,
        y + h - 0.35,
        label,
        ha="left",
        va="center",
        fontsize=12,
        fontproperties=fp_bold,
        color="#334155",
        zorder=3,
    )


ax.text(
    9,
    12.35,
    "数学 LightRAG 实际工作流（模块级）",
    ha="center",
    va="center",
    fontsize=22,
    fontproperties=fp_bold,
    color=C_TITLE,
)

group_bg(0.6, 8.0, 16.8, 3.5, "离线构建")
group_bg(0.6, 3.5, 16.8, 3.8, "在线查询（实时多路召回）")

# 离线构建链路：大分块 -> KG，及大分块 -> 小分块 -> small2big
draw_box(1.0, 9.4, 2.5, 1.2, "文档输入", C_A, bold=True)
draw_box(4.1, 9.4, 2.8, 1.2, "大分块", C_A, bold=True)
draw_box(7.5, 9.4, 3.0, 1.2, "知识图谱抽取", C_B, bold=True)
draw_box(11.1, 9.4, 2.9, 1.2, "实体消岐", C_B, bold=True)
draw_box(14.6, 9.4, 2.2, 1.2, "KG存储", C_B, bold=True)

arrow(3.5, 10.0, 4.1, 10.0)
arrow(6.9, 10.0, 7.5, 10.0)
arrow(10.5, 10.0, 11.1, 10.0)
arrow(14.0, 10.0, 14.6, 10.0)

draw_box(4.1, 8.3, 2.8, 0.9, "小分块", C_C)
draw_box(7.5, 8.3, 3.0, 0.9, "向量库构建", C_C)
draw_box(11.1, 8.3, 2.9, 0.9, "small2big映射", C_C)
draw_box(14.6, 8.3, 2.2, 0.9, "索引存储", C_C)

arrow(5.5, 9.4, 5.5, 9.2)
arrow(6.9, 8.75, 7.5, 8.75)
arrow(10.5, 8.75, 11.1, 8.75)
arrow(14.0, 8.75, 14.6, 8.75)

# 在线查询：KG 检索 + 向量数据库/BM25 多路召回（实时并行）
draw_box(1.0, 5.8, 2.8, 1.2, "用户问题", C_D, bold=True)
draw_box(4.3, 5.8, 3.1, 1.2, "查询理解", C_D, bold=True)
draw_box(7.8, 7.0, 3.0, 1.0, "知识图谱检索", C_E, bold=True, fontsize=11)
draw_box(8.0, 5.8, 3.2, 1.2, "向量数据库召回", C_E, bold=True, fontsize=11)
draw_box(11.8, 5.8, 2.8, 1.2, "BM25召回", C_E, bold=True)
draw_box(15.1, 5.8, 2.2, 1.2, "RRF融合", C_E, bold=True)
draw_box(12.8, 4.95, 3.9, 0.95, "多路召回融合", C_E, bold=True, fontsize=11)

arrow(3.8, 6.4, 4.3, 6.4)
arrow(7.4, 6.95, 7.8, 7.45)
arrow(7.4, 6.4, 8.0, 6.4)
arrow(7.4, 6.15, 11.8, 6.15)
arrow(11.2, 6.4, 15.1, 6.4)
arrow(14.6, 6.15, 15.1, 6.15)
arrow(16.2, 5.8, 14.75, 5.9)
arrow(9.3, 7.0, 13.2, 5.9)

draw_box(8.0, 4.3, 3.2, 1.0, "small2big扩展", C_E)
draw_box(11.8, 4.3, 2.8, 1.0, "Reranker", C_E)
draw_box(15.1, 4.3, 2.2, 1.0, "上下文组装", C_E)

arrow(12.8, 5.0, 9.6, 5.3)
arrow(9.6, 4.3, 11.8, 4.8)
arrow(14.6, 4.8, 15.1, 4.8)

draw_box(6.0, 2.5, 6.0, 1.2, "数学回答生成", C_D, bold=True, fontsize=13)
draw_box(12.8, 2.5, 4.5, 1.2, "答案输出", C_D, bold=True, fontsize=13)
arrow(16.2, 4.3, 9.0, 3.7)
arrow(12.0, 3.1, 12.8, 3.1)

out_path = "/home/beau/lightrag/math_rag/math_lightrag_flowchart.png"
fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor=C_BG)
plt.close(fig)
print(f"Saved to {out_path}")
