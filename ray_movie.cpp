// 仅用于瞬时曝光三角网格的多机视频。输入由 Python 打包，尺寸以像素为单位。
// 在无畸变射线坐标下跳过不相交的图块，对其余每个像素求真实三维交点。
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {
double dot3(const double* a, const double* b) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}
}

extern "C" int flightlab_cast(
    int h, int w, int tile, int count, const double* rays, const double* tiles,
    const double* faces, const double* rotation, const double* origin,
    double* depth, std::int32_t* owner) {
    if (h<=0 || w<=0 || tile<=0 || count<=0 ||
        std::int64_t(h)*w > std::numeric_limits<int>::max()) return 1;
    const int nx = 1 + (w-1)/tile, ny = 1 + (h-1)/tile;
    std::fill_n(depth, w*h, std::numeric_limits<double>::infinity());
    std::fill_n(owner, w*h, -1);
    for (int n=0; n<count; ++n) {
        // 依次为包围框、平面法向、射线原点到平面的有符号距离、三条内法向和边界。
        const double* f = faces + 20*std::int64_t(n);
        const double* normal = f+4;
        const double num = f[7];
        if (num==0.) continue;
        for (int j=0; j<ny; ++j) for (int i=0; i<nx; ++i) {
            const double* box = tiles + 4*std::int64_t(j*nx+i);
            if (box[0]>f[2] || box[1]>f[3] || box[2]<f[0] || box[3]<f[1]) continue;
            int bottom=std::min((j+1)*tile,h), right=std::min((i+1)*tile,w);
            for (int v=j*tile; v<bottom; ++v) for (int u=i*tile; u<right; ++u) {
                const int id = v*w+u;
                const double* q=rays+3*std::int64_t(id);
                if (q[0]<f[0] || q[1]<f[1] || q[0]>f[2] || q[1]>f[3]) continue;
                double ray[3];
                for (int d=0; d<3; ++d) {
                    ray[d]=q[0]*rotation[d]+q[1]*rotation[3+d]+rotation[6+d];
                }
                const double den=dot3(normal,ray);
                if (num*den<=0.) continue;
                const double z=num/den;
                if (z>=depth[id]) continue;
                double p[3];
                for (int d=0; d<3; ++d) p[d]=origin[d]+z*ray[d];
                if (dot3(p,f+8)<f[17]-1e-12 || dot3(p,f+11)<f[18]-1e-12 ||
                    dot3(p,f+14)<f[19]-1e-12) continue;
                depth[id]=z;
                owner[id]=n;
            }
        }
    }
    return 0;
}
