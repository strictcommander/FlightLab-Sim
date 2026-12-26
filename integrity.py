"""只检查生成的一致性，不读取或打分求解器输出。"""
import cv2
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Auditor:
    """用独立数值库从输入轨迹、点位和标定重建曝光中点。"""

    def __init__(self, cfg, markers):
        self.cfg = cfg
        nodes = cfg["trajectory"]
        self.origin = nodes[0]["t_ns"]
        self.pose = CubicHermiteSpline(
            [(n["t_ns"] - self.origin)*1e-9 for n in nodes],
            [n["xyz_m"] + n["rpy_rad"] for n in nodes],
            [n["v_m_s"] + n["rpy_rate_rad_s"] for n in nodes], extrapolate=False)
        aircraft = cfg["aircraft"]
        expected = {}
        for m in aircraft["markers"]:
            x, y, z = m["xyz_b_m"]
            expected[m["point_id"]] = ([x, y, z], m["radius_m"])
            if aircraft["symmetric"] and y > 0:
                expected[m["point_id"] + "_mirror"] = ([x, -y, z], m["radius_m"])
        actual = {m["point_id"]: (m["xyz_b_m"], m["radius_m"]) for m in markers}
        require(expected == actual and len(actual) == len(markers), "点位或编号错误")
        self.body = np.array([expected[m["point_id"]][0] for m in markers], float)
        self.names = [m["point_id"] for m in markers]
        self.frames = self.drops = self.count = self.visible = 0
        self.max_uv = self.max_xyz = self.max_pose = 0.0

    def frame(self, row, ref, pixels):
        cfg = self.cfg
        frame_id, index = divmod(self.frames, len(cfg["cameras"]))
        c = cfg["cameras"][index]
        nominal = (c["timestamps_ns"][frame_id] if "timestamps_ns" in c else
                   cfg["start_ns"] + cfg["period_ns"]*frame_id)
        for r in (row, ref):
            require(r["frame_id"] == frame_id and r["camera_id"] == c["camera_id"], "图像关联键错误")
        require(row["timestamp_ns"] == nominal, "采集时间错误")
        rng = np.random.default_rng([cfg["seed"], index, frame_id, 0])
        t = nominal + c["offset_ns"] + int(np.rint(rng.standard_normal()*c["jitter_ns"]))
        require(ref["t_mid_ns"] == t, "曝光时刻错误")
        rng = np.random.default_rng([cfg["seed"], index, frame_id, 1])
        lost = frame_id in c["drop_frames"] or rng.uniform() < c["drop_probability"]
        require(lost == row["dropped"] == (pixels is None), "丢帧错误")
        h, w = c["height"], c["width"]
        require(lost or pixels.shape == (h, w), "图像尺寸错误")

        state = self.pose((t-self.origin)*1e-9)
        R = Rotation.from_euler("xyz", state[3:]).as_matrix()
        pos = state[:3]
        error = max(np.abs(np.asarray(ref["R_wb"]) - R).max(),
                    np.abs(np.asarray(ref["t_wb_m"]) - pos).max())
        require(error < 1e-10, "中点位姿与插值不一致")
        self.max_pose = max(self.max_pose, float(error))
        pts = ref["points"]
        require([p["point_id"] for p in pts] == self.names, "点的编号或顺序错误")
        xyz = self.body @ R.T + pos
        delta = np.max(np.abs(xyz - [p["xyz_w_m"] for p in pts]))
        require(delta < 1e-10, "刚体点变换错误")
        self.max_xyz = max(self.max_xyz, float(delta))

        # OpenCV 的针孔接口忽略内参斜切项，故先求畸变归一化坐标再乘完整内参。
        cam = xyz @ np.asarray(c["R_cw"]).T + c["t_cw_m"]
        front = cam[:, 2] > 0
        uv = np.full((len(pts), 2), np.nan)
        if front.any():
            norm, _ = cv2.projectPoints(cam[front], np.zeros(3), np.zeros(3), np.eye(3),
                                        np.asarray(c["dist"], float))
            K = np.asarray(c["K"])
            uv[front] = norm.reshape(-1, 2) @ K[:2, :2].T + K[:2, 2]
        occupied = np.zeros((h, w), bool)
        blocked = np.zeros((h, w), bool)
        for left, top, right, bottom in c["occluders"]:
            blocked[top:bottom, left:right] = True
        for i, p in enumerate(pts):
            u, v = uv[i]
            if front[i]:
                diff = np.max(np.abs(uv[i]-p["uv_px"]))
                require(diff < 1e-7, "像点重投影不一致")
                self.max_uv = max(self.max_uv, float(diff))
            else:
                require(p["uv_px"] is None, "负深度点不应有像素坐标")
            inside = front[i] and -.5 <= u < w-.5 and -.5 <= v < h-.5
            allowed = {"visible", "self_occluded"}
            if lost:
                allowed = {"dropped"}
            elif not front[i]:
                allowed = {"behind_camera"}
            elif not inside:
                allowed = {"outside"}
            elif blocked[int(v+.5), int(u+.5)]:
                allowed = {"occluded", "self_occluded"}
            require(p["reason"] in allowed and p["visible"] == (p["reason"] == "visible"),
                    "中心可见性或遮挡记录错误")
            light = not lost and inside and any(
                a > 0 and (u-x)**2 + (v-y)**2 < r*r for x, y, r, a in c["glare"])
            require(p["glare"] == light, "反光记录错误")
            for y, a, b in p["support_runs"]:
                require(not lost and 0 <= y < h and 0 <= a < b <= w, "可见行段越界")
                require(not blocked[y, a:b].any() and not occupied[y, a:b].any(),
                        "可见行段交叠或落入遮挡范围")
                occupied[y, a:b] = True
            self.visible += int(p["visible"])
        if not lost and not c["noise_dn"] and not c["glare"] and (
                c["samples"] == 1 or c["exposure_ns"] == 0):
            require(np.all(pixels[blocked] == 130), "矩形遮挡区域不一致")
            # 贴图保留原始灰度，实拍背景也可能包含与理想黑点相同的灰度。
            if "textures" not in cfg.get("assets", {}):
                require(np.all(pixels[occupied] == 20), "圆点灰度与几何支持域不一致")
            if not cfg.get("assets") and all(face["dn"] != 20 for face in cfg["aircraft"]["surfaces"]):
                require(np.array_equal(pixels == 20, occupied), "原图中的黑点未被完整记录")
        self.frames += 1
        self.drops += int(lost)
        self.count += len(pts)

    def finish(self):
        require(self.frames == self.cfg["frame_count"]*len(self.cfg["cameras"]), "缺少采集行")
        return dict(rows=self.frames, images=self.frames-self.drops, dropped=self.drops,
                    points=self.count, visible=self.visible, max_pixel_error=self.max_uv,
                    max_position_error_m=self.max_xyz, max_pose_component_error=self.max_pose)
