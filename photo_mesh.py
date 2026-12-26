"""用已标定照片测得的曲面网格生成纹理三角面。长度为米。"""
import numpy as np
import cv2
from engine import _inverse_brown


class PhotoMesh:
    """每行按剖面排列顶点。相邻剖面首尾方向一致，沿给定视角着色。"""

    def __init__(self, camera):
        self.k = np.asarray(camera["K"], dtype=float)
        self.d = np.asarray(camera["dist"], dtype=float)
        self.R = np.asarray(camera["R_cb"], dtype=float)
        self.origin = -self.R.T @ np.asarray(camera["t_cb_m"], dtype=float)
        self.faces = []
        self.markers = []
        self.triangles = {}

    def directions(self, uv):
        u, v = np.asarray(uv, dtype=float).reshape(-1, 2).T
        y = (v-self.k[1,2])/self.k[1,1]
        x = (u-self.k[0,2]-self.k[0,1]*y)/self.k[0,0]
        x, y, _ = _inverse_brown(x, y, self.d)
        return np.c_[x, y, np.ones(len(x))] @ self.R

    def _add(self, group, vertices, dn, tex=None, uv=None):
        points = np.asarray(vertices, dtype=float)
        normal = np.cross(points[1]-points[0], points[2]-points[0])
        if np.linalg.norm(normal) < 1e-14:
            raise ValueError(f"{group} 出现退化三角形")
        name = f"{group}_{len(self.faces):05d}"
        f = dict(name=name, vertices_m=points.tolist(), dn=int(dn))
        if uv is not None:
            if tex is None:
                raise ValueError("逐顶点纹理坐标需要纹理图")
            f.update(paint="both", texture=tex, uv_px=np.asarray(uv).tolist())
        elif tex is not None:
            sign = normal @ (self.origin-points[0])
            if sign == 0:
                raise ValueError(f"{group} 沿视线退化")
            f.update(group=group, paint="positive" if sign>0 else "negative", texture=tex)
            self.triangles.setdefault(group, []).append((name, points))
        self.faces.append(f)

    def strip(self, group, grid, dn, texture=None, uv_grid=None):
        grid = np.asarray(grid, dtype=float)
        if grid.ndim != 3 or min(grid.shape[:2]) < 2 or grid.shape[-1] != 3:
            raise ValueError("剖面网格应为 M×N×3")
        if uv_grid is not None:
            uv_grid = np.asarray(uv_grid, dtype=float)
            if uv_grid.shape != grid.shape[:2] + (2,) or not np.isfinite(uv_grid).all():
                raise ValueError("每个网格顶点需要一对有限的纹理坐标")
        for j in range(len(grid)-1):
            for i in range(grid.shape[1]-1):
                for ids in ([(j,i), (j+1,i), (j+1,i+1)], [(j,i), (j+1,i+1), (j,i+1)]):
                    uv = None if uv_grid is None else [uv_grid[k] for k in ids]
                    self._add(group, [grid[k] for k in ids], dn, texture, uv)

    def solid(self, group, top, bottom, dn, edge_dn, texture, *, back_texture=None, back_uv=None):
        """以同拓扑的上下表面和四条侧带围成封闭结构。"""
        top, bottom = np.asarray(top), np.asarray(bottom)
        if top.shape != bottom.shape:
            raise ValueError("两个表面剖面数不符")
        self.strip(group, top, dn, texture)
        if (back_texture is None) != (back_uv is None):
            raise ValueError("背面纹理图和逐顶点坐标须同时提供")
        self.strip(group, bottom, dn, back_texture, back_uv)
        for a, b in ((top[:, 0],bottom[:, 0]),(top[:, -1],bottom[:, -1]),
                     (top[0],bottom[0]),(top[-1],bottom[-1])):
            self.strip(group, np.stack((a,b)), edge_dn)

    def locate(self, group, pixels):
        """从纹理相机发出射线，对整个表面求交，返回最近的正深度点。"""
        names, faces = zip(*self.triangles[group])
        mesh = np.asarray(faces)
        a = mesh[:, 0]
        e = mesh[:, 1]-a
        f = mesh[:, 2]-a
        normal = np.cross(e,f)
        direction = self.directions(pixels)
        den = direction @ normal.T
        depth = np.full_like(den, np.inf)
        np.divide(np.sum((a-self.origin)*normal,axis=1), den, out=depth, where=den!=0)
        # 三角形的重心坐标。仅将正向且落在三角形内的交点计入深度比较。
        d = self.origin-a
        # 用平面法向和两边的对偶基计算面内坐标，避免与相机姿态约定耦合。
        L = np.column_stack(np.nonzero(np.isfinite(depth) & (depth>0)))
        i,j = L.T
        delta = d[j] + depth[i,j,None]*direction[i]
        n2 = np.sum(normal[j]**2,axis=1)
        u = np.sum(np.cross(delta,f[j])*normal[j],axis=1)/n2
        v = np.sum(np.cross(e[j],delta)*normal[j],axis=1)/n2
        ok = (u >= -1e-10) & (v >= -1e-10) & (u+v <= 1+1e-10)
        valid = np.full_like(depth, np.inf)
        valid[i[ok],j[ok]] = depth[i[ok],j[ok]]
        hit = valid.argmin(axis=1)
        distance = valid.min(axis=1)
        if not np.all(np.isfinite(distance)):
            raise ValueError(f"{group} 有点在面片外 {np.asarray(pixels)[~np.isfinite(distance)].tolist()}")
        return self.origin + distance[:,None]*direction, distance, [names[k] for k in hit]

    def measure(self, group, observations, prefix):
        """每行输入为像素中心和等面积半径，按局部透视面积比例换算半径。"""
        p = np.asarray(observations, float)
        pos, _, names = self.locate(group, p[:,:2])
        face = dict(self.triangles[group])
        for i, (center, r, name) in enumerate(zip(pos, p[:,2], names)):
            a, b, c = face[name]
            axis = b-a
            axis /= np.linalg.norm(axis)
            normal = np.cross(axis,c-a)
            normal /= np.linalg.norm(normal)
            basis = np.stack((axis,np.cross(normal,axis)))
            _, J = cv2.projectPoints(center.reshape(1,3), self.R, -self.R@self.origin, self.k, self.d)
            area = abs(np.linalg.det(J[:,3:6] @ self.R @ basis.T))
            if not np.isfinite(area) or area<=0:
                raise ValueError("圆点投影退化")
            self.markers.append(dict(point_id=f"{prefix}{i+1:03d}", surface=name,
                                     xyz_b_m=center.tolist(), radius_m=float(r/np.sqrt(area))))
        return pos
