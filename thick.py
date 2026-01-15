import json
import numpy as np
import matplotlib.pyplot as plt


# 文件路径

PLY1_PATH = "D:/workspace/3D/laser-scanning-master/new_version/laser_line4.ply"   # 1个盒子
PLY2_PATH = "D:/workspace/3D/laser-scanning-master/new_version/laser_line3.ply"   # 2个盒子
PLANE_JSON_PATH = "d:/workspace/images/test/laser_planes.json"
PLANE_FRAME_INDEX = 1

# 点显示采样
MAX_PLOT_POINTS = 200000



# 1) 读取 PLY

def load_ply_xyz(path: str) -> np.ndarray:
    from plyfile import PlyData
    ply = PlyData.read(path)
    v = ply["vertex"]
    x = np.asarray(v["x"], dtype=np.float64)
    y = np.asarray(v["y"], dtype=np.float64)
    z = np.asarray(v["z"], dtype=np.float64)
    return np.stack([x, y, z], axis=1)



# 2) 读取 JSON 平面 (origin, normal)
  
#    { "laser_planes": [ { "frame_index": 1, "origin":[...], "normal":[...] }, ... ] }

def load_plane_from_json(path: str, frame_index: int = 1):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    planes = data.get("laser_planes", [])
    if not planes:
        raise ValueError("JSON里找不到 laser_planes")

    chosen = None
    for p in planes:
        if int(p.get("frame_index", -1)) == int(frame_index):
            chosen = p
            break
    if chosen is None:
        chosen = planes[0]

    origin = np.array(chosen["origin"], dtype=np.float64).reshape(3)
    normal = np.array(chosen["normal"], dtype=np.float64).reshape(3)
    n = normal / (np.linalg.norm(normal) + 1e-12)
    return origin, n



# 3) 平面基向量 + 投影到平面 + 转 (u,v)

def make_plane_basis(n_unit: np.ndarray):
    n = n_unit
    tmp = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(tmp, n)) > 0.9:
        tmp = np.array([0.0, 1.0, 0.0])
    e1 = np.cross(n, tmp)
    e1 /= (np.linalg.norm(e1) + 1e-12)
    e2 = np.cross(n, e1)
    e2 /= (np.linalg.norm(e2) + 1e-12)
    return e1, e2  # 都是单位向量，且互相正交

def project_to_plane(P: np.ndarray, origin: np.ndarray, n_unit: np.ndarray):
    Q = P - origin.reshape(1, 3)
    dist = (Q @ n_unit.reshape(3, 1))  # (N,1)
    return P - dist * n_unit.reshape(1, 3)

def to_plane_uv(P: np.ndarray, origin: np.ndarray, n_unit: np.ndarray):
    e1, e2 = make_plane_basis(n_unit)
    Pp = project_to_plane(P, origin, n_unit)
    Q = Pp - origin.reshape(1, 3)
    u = Q @ e1.reshape(3, 1)
    v = Q @ e2.reshape(3, 1)
    return np.concatenate([u, v], axis=1)  # (N,2)



# 4) 交互选点：点击两次，自动吸附最近点，输出距离

class Picker2D:
    def __init__(self, ax, uv, color="r", name="cloud"):
        self.ax = ax
        self.uv = uv
        self.name = name
        self.color = color
        self.selected = []  # list of (u,v)
        self.markers = []
        self.line = None
        self.text = None

    def nearest_point(self, x, y):
        # 简单最近邻（O(N)），数据太大时也够用，因为只点两下
        d2 = (self.uv[:, 0] - x) ** 2 + (self.uv[:, 1] - y) ** 2
        idx = int(np.argmin(d2))
        return self.uv[idx], idx

    def onclick(self, event):
        if event.inaxes != self.ax:
            return
        if event.button != 1:  # 左键
            return

        (p, idx) = self.nearest_point(event.xdata, event.ydata)
        self.selected.append(p)

        m = self.ax.scatter([p[0]], [p[1]], s=60, marker="x", c=self.color)
        self.markers.append(m)

        if len(self.selected) == 2:
            p1 = self.selected[0]
            p2 = self.selected[1]
            dist = float(np.linalg.norm(p2 - p1))

            # 画线
            if self.line is not None:
                self.line.remove()
            self.line, = self.ax.plot([p1[0], p2[0]], [p1[1], p2[1]], c=self.color, linewidth=2)

            # 写文本
            msg = f"{self.name} distance = {dist:.6f} m"
            print(msg)
            if self.text is not None:
                self.text.remove()
            self.text = self.ax.text(
                0.02, 0.98, msg,
                transform=self.ax.transAxes,
                verticalalignment="top",
                fontsize=12,
                bbox=dict(facecolor="white", alpha=0.7, edgecolor="none")
            )
            self.ax.figure.canvas.draw()

            # 选完两点后，继续点会重新开始
            self.selected = []


def maybe_downsample(uv, max_n=200000):
    if len(uv) <= max_n:
        return uv
    idx = np.random.choice(len(uv), size=max_n, replace=False)
    return uv[idx]


def main():
    P1 = load_ply_xyz(PLY1_PATH)
    P2 = load_ply_xyz(PLY2_PATH)
    origin, n_unit = load_plane_from_json(PLANE_JSON_PATH, PLANE_FRAME_INDEX)

    uv1 = to_plane_uv(P1, origin, n_unit)
    uv2 = to_plane_uv(P2, origin, n_unit)

    uv1p = maybe_downsample(uv1, MAX_PLOT_POINTS)
    uv2p = maybe_downsample(uv2, MAX_PLOT_POINTS)

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(uv1p[:, 0], uv1p[:, 1], s=1, alpha=0.35, label="Cloud1 (1 box)")
    ax.scatter(uv2p[:, 0], uv2p[:, 1], s=1, alpha=0.35, label="Cloud2 (2 boxes)")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("u (m)  [in laser plane]")
    ax.set_ylabel("v (m)  [in laser plane]")
    ax.set_title("Projected to laser plane (u,v). Left-click twice to measure distance (snap to nearest point)")
    ax.grid(True)
    ax.legend()

    picker = Picker2D(ax, uv2p, color="r", name="Cloud2")  # 你也可以换成 uv1p
    cid = fig.canvas.mpl_connect("button_press_event", picker.onclick)

    plt.show()


if __name__ == "__main__":
    main()
