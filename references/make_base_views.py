"""从 Rhino 3dm 生成 Skill 输入的线稿底图（平面 / 剖面 / 轴测）。

用途：本项目模型为白模体块，脚本直接读取 3dm 生成等比例线稿，
保证三张底图使用同一坐标系统与同一比例，供 SKILL.md 的锁定规则核对。
"""
import os, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MP, Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import rhino3dm

SRC = os.environ["SRC_3DM"]
OUT = os.environ["OUT_DIR"]
DESIGN_X_MIN = 1500.0   # 设计主体所在范围（模型坐标系, 单位 m）

def load():
    m = rhino3dm.File3dm.Read(SRC)
    items = []
    for o in m.Objects:
        g = o.Geometry
        bb = g.GetBoundingBox()
        z0, z1 = bb.Min.Z, bb.Max.Z
        if isinstance(g, rhino3dm.Extrusion):
            p = g.Profile3d(0, 0)
            pts = np.array([[p.Point(i).X, p.Point(i).Y] for i in range(p.PointCount)])
        else:
            me = g.Faces[0].GetMesh(rhino3dm.MeshType.Any)
            pts = np.array([[me.Vertices[i].X, me.Vertices[i].Y] for i in range(len(me.Vertices))])
            pts = np.unique(np.round(pts, 3), axis=0)
        if len(pts) < 3:
            # 退化成直线段的薄墙
            pts = np.array([[pts[:, 0].min(), pts[:, 1].min()],
                            [pts[:, 0].max(), pts[:, 1].min()],
                            [pts[:, 0].max(), pts[:, 1].max()],
                            [pts[:, 0].min(), pts[:, 1].max()]])
        items.append(dict(pts=pts, z0=z0, z1=z1, design=bb.Min.X > DESIGN_X_MIN))
    return items

def draw_plan(items, path):
    fig, ax = plt.subplots(figsize=(11, 11))
    for it in sorted(items, key=lambda i: i["design"]):
        if it["design"] or it["z1"] - it["z0"] < 6:
            continue
        ax.add_patch(MP(it["pts"], closed=True, fc="#dcdcdc", ec="#9a9a9a", lw=0.5, zorder=1))
    d = [i for i in items if i["design"]]
    shell = max(d, key=lambda i: i["pts"].shape[0])
    ax.add_patch(MP(shell["pts"], closed=True, fc="#ffffff", ec="#111111", lw=1.6, zorder=3))
    for it in d:
        if it is shell:
            continue
        ax.add_patch(MP(it["pts"], closed=True, fc="none", ec="#c0392b", lw=1.0, ls=(0, (6, 3)), zorder=4))
    x0, y0 = shell["pts"][:, 0].min(), shell["pts"][:, 1].min()
    x1, y1 = shell["pts"][:, 0].max(), shell["pts"][:, 1].max()
    pad = 60
    ax.set_xlim(x0 - pad, x1 + pad); ax.set_ylim(y0 - pad, y1 + pad)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    # 比例尺 50m
    bx, by = x0, y0 - 25
    ax.plot([bx, bx + 50], [by, by], color="#111111", lw=2.4, solid_capstyle="butt")
    ax.text(bx + 25, by - 9, "0          50 m", ha="center", va="top", fontsize=7)
    ax.annotate("", xy=(x1 + 22, y0), xytext=(x1 + 22, y1),
                arrowprops=dict(arrowstyle="<->", lw=0.8, color="#555"))
    ax.text(x1 + 32, (y0 + y1) / 2, f"{y1 - y0:.0f} m", rotation=90, va="center", fontsize=8, color="#333")
    ax.annotate("", xy=(x0, y1 + 22), xytext=(x1, y1 + 22),
                arrowprops=dict(arrowstyle="<->", lw=0.8, color="#555"))
    ax.text((x0 + x1) / 2, y1 + 30, f"{x1 - x0:.0f} m", ha="center", fontsize=8, color="#333")
    plt.tight_layout()
    plt.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)

def draw_section(items, cut_y, path):
    fig, ax = plt.subplots(figsize=(13, 6))
    for it in items:
        if not it["design"]:
            continue
        pts = it["pts"]
        xs = []
        n = len(pts)
        for i in range(n):
            a, b = pts[i], pts[(i + 1) % n]
            if (a[1] - cut_y) * (b[1] - cut_y) < 0:
                t = (cut_y - a[1]) / (b[1] - a[1])
                xs.append(a[0] + t * (b[0] - a[0]))
        if len(xs) < 2:
            continue
        ax.add_patch(Rectangle((min(xs), it["z0"]), max(xs) - min(xs), it["z1"] - it["z0"],
                               fc="#2b2b2b", ec="#000000", lw=0.8))
    xlo = min(i["pts"][:, 0].min() for i in items if i["design"]) - 20
    xhi = max(i["pts"][:, 0].max() for i in items if i["design"]) + 20
    ax.plot([xlo, xhi], [0, 0], color="#111", lw=1.6)
    ax.axhline(32, color="#1f4fd8", lw=0.8, ls="--")
    ax.axhline(17, color="#c0392b", lw=0.8, ls="--")
    ax.text(xlo + 2, 32.8, "外轮廓净高 32 m", fontsize=8, color="#1f4fd8")
    ax.text(xlo + 2, 17.8, "内层墙体 17 m", fontsize=8, color="#c0392b")
    ax.set_xlim(xlo, xhi); ax.set_ylim(-3, 38)
    ax.set_aspect("equal"); ax.set_yticks([0, 5, 10, 17, 20, 25, 30, 32])
    ax.set_xticks([]); ax.tick_params(labelsize=7)
    for s in ["top", "right", "bottom"]:
        ax.spines[s].set_visible(False)
    plt.tight_layout()
    plt.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)

def draw_axo(items, path, yaw=-55, pitch=26, margin=0.06):
    """轴测线稿：自写投影 + 画家算法，输出 2D 图（非 mplot3d，避免遮挡错乱）。"""
    fig, ax = plt.subplots(figsize=(13, 10))
    des = [i for i in items if i["design"]]
    allpts = np.vstack([np.column_stack([i["pts"], np.full(len(i["pts"]), i["z1"])]) for i in des])
    center = (allpts.min(0) + allpts.max(0)) / 2.0
    cam = center + np.array([0.0, 0.0, 0.0]) + np.array(
        [math.cos(math.radians(pitch)) * math.cos(math.radians(yaw)),
         math.cos(math.radians(pitch)) * math.sin(math.radians(yaw)),
         math.sin(math.radians(pitch))]) * 900.0
    f = center - cam
    f = f / np.linalg.norm(f)
    r = np.cross(f, np.array([0, 0, 1.0]))
    r = r / np.linalg.norm(r)
    u = np.cross(r, f)

    def proj(P):
        d = P - cam
        return np.stack([d @ r, d @ u], -1), d @ f

    faces = []
    for it in des:
        pts, z0, z1 = it["pts"], it["z0"], it["z1"]
        n = len(pts)
        for i in range(n):
            a, b = pts[i], pts[(i + 1) % n]
            faces.append(np.array([[a[0], a[1], z0], [b[0], b[1], z0],
                                   [b[0], b[1], z1], [a[0], a[1], z1]]))
        faces.append(np.column_stack([pts, np.full(n, z1)]))
        faces.append(np.column_stack([pts, np.full(n, z0)]))

    drawn = []
    obj_cent = np.mean([np.column_stack([i["pts"], np.full(len(i["pts"]), (i["z0"] + i["z1"]) / 2)]).mean(0)
                        for i in des], 0)
    for p in faces:
        p2, dep = proj(p)
        normal = np.cross(p[1] - p[0], p[2] - p[0])
        nl = np.linalg.norm(normal)
        if nl < 1e-9:
            continue
        normal /= nl
        if np.dot(normal, p.mean(0) - obj_cent) < 0:   # 统一朝外
            normal = -normal
        if np.dot(normal, p.mean(0) - cam) > 0:        # 背面剔除
            continue
        lam = abs(normal @ (np.array([0.45, 0.55, 0.70]) /
                            np.linalg.norm([0.45, 0.55, 0.70])))
        shade = 0.55 + 0.42 * lam
        if normal[2] < -0.9:      # 底面不画
            continue
        drawn.append((dep.mean(), p2, shade, normal[2] > 0.9))
    walls = [d for d in drawn if not d[3]]
    tops = [d for d in drawn if d[3]]
    for _, p2, shade, _ in sorted(walls, key=lambda t: -t[0]) + sorted(tops, key=lambda t: -t[0]):
        ax.add_patch(MP(p2, closed=True, fc=str(shade), ec="#1a1a1a", lw=0.6, joinstyle="round"))
    xs = np.concatenate([d[1][:, 0] for d in drawn])
    ys = np.concatenate([d[1][:, 1] for d in drawn])
    ax.set_xlim(xs.min() - 10, xs.max() + 10)
    ax.set_ylim(ys.min() - 10, ys.max() + 10)
    ax.set_aspect("equal"); ax.set_axis_off()
    plt.tight_layout()
    plt.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)

if __name__ == "__main__":
    items = load()
    draw_plan(items, os.path.join(OUT, "01_plan.png"))
    draw_section(items, -500.0, os.path.join(OUT, "02_section.png"))
    draw_axo(items, os.path.join(OUT, "03_perspective.png"))
    print("done")