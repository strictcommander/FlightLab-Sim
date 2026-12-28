// 以机体为固定坐标系。每一根光线只取最近的正向交点，不按三角面中心排序。
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

namespace {
using std::max;
using std::min;
using std::vector;
using V = std::array<double,3>;
constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double eps = std::numeric_limits<double>::epsilon();
thread_local std::string message;
V vec(const double *p) { return {p[0],p[1],p[2]}; }
V operator+(V a, V b) { return {a[0]+b[0],a[1]+b[1],a[2]+b[2]}; }
V operator-(V a, V b) { return {a[0]-b[0],a[1]-b[1],a[2]-b[2]}; }
V operator*(V a, double b) { return {a[0]*b,a[1]*b,a[2]*b}; }
double dot(V a, V b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
double sq(V a) { return dot(a,a); }
V cross(V a, V b) {
    return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}
struct Box {
    V low{inf,inf,inf},high{-inf,-inf,-inf};
    void add(V p) {
        for (int j=0;j<3;j++) {
            low[j]=min(low[j],p[j]);
            high[j]=max(high[j],p[j]);
        }
    }
    bool hit(V o,V inv,double limit) const {
        double l=0.0,h=limit;
        for(int j=0;j<3;j++) {
            if (std::isinf(inv[j])) {
                if (o[j]<low[j] || o[j]>high[j]) return false;
            } else {
                double a=(low[j]-o[j])*inv[j],b=(high[j]-o[j])*inv[j];
                l=max(l,min(a,b)); h=min(h,max(a,b));
                if (l>h*(1+8*eps)) return false;
            }
        }
        return h>0.0;
    }
    bool near(V p,double r2) const {
        double d=0;
        for(int i=0;i<3;i++) {
            double a=max({low[i]-p[i],0.,p[i]-high[i]});
            d+=a*a;
        }
        return d<=r2;
    }
};
struct Node {
    Box box;
    int lo=0,hi=0,u=-1,v=-1,axis=-1;
};
struct Face {
    std::array<int,3> index;
    V normal,center;
    vector<int> paint;
};
struct Mark {
    V point;
    double inner2,outer2;
    bool white;
};
struct Result {
    double t;
    int id;
};

// 标记只沿球内的共边传播。坐标完全相同的未焊接网格缝也具有相同的边。
struct Engine {
    vector<V> vertices;
    vector<Face> faces;
    vector<int> order;
    vector<Node> nodes;
    vector<Mark> marks;

    Engine(const double *p,int nv,const int32_t *f,int nf,const int32_t *anchors,
           const double *data,int nm) {
        if(nv<3 || nf<1 || nm<0) throw std::runtime_error("网格维度无效");
        vertices.reserve(nv);
        for(int i=0;i<nv;i++) vertices.push_back(vec(p+3*i));
        faces.resize(nf);
        order.reserve(nf);
        for(int i=0;i<nf;i++){
            Face &a=faces[i];
            for (int j=0;j<3;j++){
                int k=f[3*i+j];
                if (k<0 || k>=nv) throw std::runtime_error("三角形索引越界");
                a.index[j]=k;
            }
            auto x=vertices[a.index[0]],y=vertices[a.index[1]],z=vertices[a.index[2]];
            V n=cross(y-x,z-x);
            double d=std::sqrt(sq(n));
            // 零面积三角形没有面积贡献，保留原索引，禁止在其上附着标记。
            if (d==0) continue;
            if (!std::isfinite(d)) throw std::runtime_error("三角形面积非有限");
            a.normal=n*(1/d); a.center=(x+y+z)*(1./3.);
            order.push_back(i);
        }
        if(order.empty()) throw std::runtime_error("模型不含有面积的三角形");
        nodes.reserve(order.size()/2+4);
        build(0,int(order.size()));
        for(int i=0;i<nm;i++){
            auto v=data+6*i;
            if(anchors[i]<0 || anchors[i]>=nf || sq(faces[anchors[i]].normal)==0)
                throw std::runtime_error("标记附着面退化或越界");
            marks.push_back({vec(v),v[3]*v[3],v[4]*v[4],v[5]==1});
            paint(i,anchors[i]);
        }
    }

    int build(int lo,int hi) {
        Node item; item.lo=lo; item.hi=hi;
        Box centers;
        for(int w=lo;w<hi;w++){
            const Face &f=faces[order[w]];
            for(int j:f.index)item.box.add(vertices[j]);
            centers.add(f.center);
        }
        int id=int(nodes.size());
        nodes.push_back(item);
        if(hi-lo>8) {
            V span=centers.high-centers.low;
            int k=int(std::max_element(span.begin(),span.end())-span.begin());
            int mid=lo+(hi-lo)/2;
            std::nth_element(order.begin()+lo,order.begin()+mid,order.begin()+hi,[&](int a,int b){
                return faces[a].center[k]<faces[b].center[k] ||
                     (faces[a].center[k]==faces[b].center[k] && a<b);
            });
            int left=build(lo,mid),right=build(mid,hi);
            nodes[id].u=left; nodes[id].v=right; nodes[id].axis=k;
        }
        return id;
    }

    void collect(int id,const Mark &m,vector<int> &list) const {
        const Node &a=nodes[id];
        if(!a.box.near(m.point,m.outer2))return;
        if(a.axis>=0){collect(a.u,m,list);collect(a.v,m,list);return;}
        for(int k=a.lo;k<a.hi;k++)list.push_back(order[k]);
    }

    void paint(int id,int anchor) {
        const auto &m=marks[id];
        vector<int> candidates;
        collect(0,m,candidates);
        std::map<std::pair<V,V>,int> edges;
        vector<int> parents(candidates.size());
        std::iota(parents.begin(),parents.end(),0);
        auto find=[&](int j){
            while(parents[j]!=j){parents[j]=parents[parents[j]];j=parents[j];}
            return j;
        };
        int start=-1;
        for(int i=0;i<int(candidates.size());i++) {
            int face=candidates[i];
            if(face==anchor) start=i;
            const auto &f=faces[face];
            for(int k=0;k<3;k++) {
                V a=vertices[f.index[k]], b=vertices[f.index[(k+1)%3]];
                if(b<a) std::swap(a,b);
                V d=b-a;
                double t=std::clamp(dot(m.point-a,d)/sq(d),0.,1.);
                if(sq(a+d*t-m.point)>m.outer2) continue;
                auto it=edges.emplace(std::make_pair(a,b),i);
                if(!it.second) parents[find(i)]=find(it.first->second);
            }
        }
        if(start<0) throw std::runtime_error("标记不在指定面附近");
        for(int i=0;i<int(candidates.size());i++){
            if(find(i)!=find(start))continue;
            auto &group=faces[candidates[i]].paint;
            for(int other:group) {
                const auto &q=marks[other];
                double reach=std::sqrt(q.outer2)+std::sqrt(m.outer2);
                if(sq(q.point-m.point)<reach*reach)
                    throw std::runtime_error("同一面片的标记范围重叠，序号 "+std::to_string(other)+" 和 "+std::to_string(id));
            }
            group.push_back(id);
        }
    }

    // 阴影射线只需判断灯与交点间有无阻挡，排除发射面本身而不排除其相邻面。
    template<bool shadow=false>
    Result cast(V o,V d,double limit,int ignore=-1) const {
        Result h{limit,-1};
        V inv{1/d[0],1/d[1],1/d[2]};
        int stack[64],count=0;
        stack[count++]=0;
        while(count){
            const Node &q=nodes[stack[--count]];
            if(!q.box.hit(o,inv,h.t))continue;
            if(q.axis>=0) {
                bool forward=d[q.axis]>=0;
                stack[count++]=forward?q.v:q.u;
                stack[count++]=forward?q.u:q.v;
                continue;
            }
            for(int k=q.lo;k<q.hi;k++){
                int id=order[k];
                if constexpr(shadow)if(id==ignore)continue;
                const Face &f=faces[id];
                V a=vertices[f.index[0]];
                V e=vertices[f.index[1]]-a,g=vertices[f.index[2]]-a;
                V p=cross(d,g),s=o-a;
                double det=dot(e,p);
                if(det==0.)continue;
                double u=dot(s,p)/det;
                if(u < -16*eps || u>1+16*eps)continue;
                V b=cross(s,e);
                double v=dot(d,b)/det;
                if(v < -16*eps || u+v>1+16*eps)continue;
                double t=dot(g,b)/det;
                if constexpr(shadow)if(t>0 && t<limit)return {t,id};
                if(t>0 && (t<h.t || (t==h.t && id<h.id))) h={t,id};
            }
        }
        return h;
    }
};

// 漫反射与 GGX 介质表面高光。灯的强度以照向点正对灯光时的漫反射亮度为基准。
// 只对直射光追踪遮挡。环境项汇总室内漫射，不作多次间接光追踪。
double illuminated(const Engine &m,const double *p,const std::array<V,4>& lamps,
                   int id,V point,V n,V view,double color,double bias) {
    const int count=int(p[7]);
    const double ambient=p[3],strength=(1-ambient)*p[19];
    if(strength==0)return color*ambient;
    const double nv=std::clamp(dot(n,view),0.,1.);
    const double a2=p[18];
    const double gv=2/(nv+std::sqrt(a2+(1-a2)*nv*nv));
    const V start=point+n*bias;
    double sum=0.;
    for(int k=0;k<count;k++) {
        V to=lamps[k]-point;
        const double r2=sq(to);
        if(!(r2>0 && std::isfinite(r2)))throw std::runtime_error("灯光位置与表面重合或无效");
        V L=to*(1/std::sqrt(r2));
        const double nl=dot(n,L), emit=dot(vec(p),L);
        if(nl<=0 || emit<=0)continue;
        if(m.cast<true>(start,lamps[k]-start,1.,id).id>=0)continue;
        V half=L+view;
        half=half*(1/std::sqrt(sq(half)));
        const double nh=std::clamp(dot(n,half),0.,1.);
        const double gl=2*nl/(nl+std::sqrt(a2+(1-a2)*nl*nl));
        const double z=1-std::clamp(dot(view,half),0.,1.);
        const double F=.04+.96*z*z*z*z*z;
        const double s=nh*nh*(a2-1)+1;
        const double specular=.25*F*gv*gl*a2/(s*s);
        const double diffuse=(1-F)*color*nl;
        sum+=(diffuse+255*specular)*emit*(p[17]/r2);
    }
    return color*ambient+strength*sum/count;
}

// 从畸变后的像素中心恢复针孔光线，牛顿迭代采用 Brown 模型的解析导数。
void invert(double &x,double &y,const double *k) {
    if(k[4]==0 && k[5]==0 && k[6]==0 && k[7]==0 && k[8]==0)return;
    const double u=x,v=y;
    for(int it=0;it<25;it++){
        double r=x*x+y*y;
        double a=1+r*(k[4]+r*(k[5]+r*k[8]));
        double b=2*(k[4]+r*(2*k[5]+3*r*k[8]));
        double dx=x*a+2*k[6]*x*y+k[7]*(r+2*x*x)-u;
        double dy=y*a+k[6]*(r+2*y*y)+2*k[7]*x*y-v;
        double xx=a+b*x*x+2*k[6]*y+6*k[7]*x;
        double yy=a+b*y*y+6*k[6]*y+2*k[7]*x;
        double xy=b*x*y+2*k[6]*x+2*k[7]*y;
        double det=xx*yy-xy*xy;
        if(!(det>0 && xx>0 && std::isfinite(det)))
            throw std::runtime_error("畸变在画面内不可局部求逆");
        if(max(std::abs(dx),std::abs(dy))<2e-14)return;
        x-=(yy*dx-xy*dy)/det;
        y-=(xx*dy-xy*dx)/det;
    }
    throw std::runtime_error("畸变反算未收敛");
}
void render(const Engine &m,const double *tr,const double *k,const double *photo,
            const int32_t *area,float *image,const uint8_t *back,double *stat) {
    const V o=vec(tr),right=vec(tr+3),down=vec(tr+6),forward=vec(tr+9);
    const V sun=vec(photo);
    if(photo[7]!=0 && photo[7]!=1 && photo[7]!=4)throw std::runtime_error("灯面采样数无效");
    const V center=vec(photo+8),la=vec(photo+11),lb=vec(photo+14);
    const std::array<V,4> lamps{center+la,center-la,center+lb,center-lb};
    const double originScale=std::sqrt(sq(o));
    int w=area[0],h=area[1],ss=area[6];
    if(ss<1 || ss>8 || area[2]<0 || area[3]<0 || area[4]>w || area[5]>h)
        throw std::runtime_error("传感器或采样边界无效");
    double weight=photo[5]/(ss*ss);
    for(int y=area[3];y<area[5];y++)for(int x=area[2];x<area[4];x++){
        size_t pos=size_t(y)*w+x;
        double bg=back?back[pos]:photo[6];
        double sum=0;
        for(int j=0;j<ss;j++)for(int i=0;i<ss;i++){
            double u=x+(i+.5)/ss-.5,v=y+(j+.5)/ss-.5;
            double a=(u-k[2])/k[0],b=(v-k[3])/k[1];
            invert(a,b,k);
            V d=forward+right*a+down*b;
            auto hit=m.cast(o,d,inf);
            if(hit.id<0)continue;
            const Face &face=m.faces[hit.id];
            V n=face.normal;
            if(dot(n,d)>0)n=n*(-1);
            double color=photo[4];
            V location=o+d*hit.t;
            if(!face.paint.empty()){
                for(int p:face.paint){
                    const Mark &ink=m.marks[p];
                    double r2=sq(location-ink.point);
                    if(r2>ink.outer2)continue;
                    color=(ink.white && r2<=ink.inner2)?255.:0.;
                    stat[p*3]+=weight;
                    stat[p*3+1]+=weight*u;
                    stat[p*3+2]+=weight*v;
                    break;
                }
            }
            if(photo[7]>0){
                const double dist=std::sqrt(sq(d));
                // 相对几何尺度的浮点舍入余量，仅用于二次射线起点。
                const double bias=128*eps*(originScale+std::sqrt(sq(location))+dist*hit.t);
                sum+=illuminated(m,photo,lamps,hit.id,location,n,d*(-1/dist),color,bias)-bg;
            }else{
                double light=photo[3]+(1-photo[3])*std::clamp(dot(n,sun),0.,1.);
                sum+=light*color-bg;
            }
        }
        image[pos]+=float(sum*weight);
    }
}
}

API int fl_version(){return 2;}
API const char *fl_message(){return message.c_str();}
API Engine *fl_create(const double *v,int nv,const int32_t *f,int nf,
                      const int32_t *a,const double *m,int nm){
    try {return new Engine(v,nv,f,nf,a,m,nm);}
    catch(const std::exception &e){message=e.what();return nullptr;}
}
API void fl_delete(Engine *m){delete m;}
API int fl_frame(const Engine *m,const double *tr,const double *k,const double *photo,
                 const int32_t *area,float *image,const uint8_t *back,double *stat){
    try {render(*m,tr,k,photo,area,image,back,stat);return 0;}
    catch(const std::exception &e){message=e.what();return -1;}
}
API void fl_occlusion(const Engine *m,const double *eye,uint8_t *blocked){
    // 参数 1 是球心在附着面的位置。数值余量仅用于消掉交点舍入误差。
    V o=vec(eye);
    for(size_t i=0;i<m->marks.size();i++){
        const auto &point=m->marks[i].point;
        V d=point-o;
        auto h=m->cast(o,d,1.);
        if(h.id<0){blocked[i]=0;continue;}
        const auto &normal=m->faces[h.id].normal;
        double gap=std::abs(dot(d,normal))*(1-h.t);
        double scale=std::sqrt(sq(o))+std::sqrt(sq(point))+std::sqrt(sq(d));
        blocked[i]=gap>128*eps*scale;
    }
}
