# FlightLab-Sim

给定飞机表面、黑点、六自由度轨迹和相机参数，生成带时间戳的多机灰度原图。每次采集都把原图和标定放在一起，把三维坐标、姿态、身份与可见性另存。生成端自检只核对输入与输出是否一致，不评判测量算法。

## 运行示例

用 Python 3.13 在独立环境中安装依赖，然后运行示例。示例默认有 5 台相机，每台计划拍摄 4 帧。运行时间写入北京时间日志。

```bash
python -m pip install -r requirements.txt
python simulate.py demo
```

`demo` 用同一套飞机、轨迹和相机分别生成 `clean` 和 `perturbed`。前者为无噪声、瞬时曝光。后者用 8 ms 曝光、5 次时间采样，逐台加入时钟偏移和灰度噪声。第一台相机有遮挡和反光，其他相机有时间抖动，第二台相机的帧 1 固定丢失。两组都保留各相机的镜头畸变。

把 `runs/RUN_ID` 换成命令输出的目录。第一行重放全部原图，第二行只读两份公开采集包，生成可离线打开的 `compare.html`。页面可切换机位、逐帧回放和对照灰度。图片嵌入页面，适用于小样例。

```bash
python simulate.py verify runs/RUN_ID
python simulate.py preview runs/RUN_ID/clean/public runs/RUN_ID/perturbed/public
```

要按自己的参数采集，把 `example.json` 复制到项目之外，修改后用 `generate`。这个命令直接使用配置中的误差参数。省略 `--cameras` 选用全部机位，指定时选取列表前 N 台，N 至少为 2。

```bash
python simulate.py generate --config ../my_plane.json --cameras 3 --output ../captures
```

每次运行创建新目录，`START.json` 记录命令、工作目录、进程和依赖版本。仅使用已写出 `READY.json` 的采集。程序不续写旧目录。复现时使用相同版本的依赖、相机顺序和种子。公开的教学配置仅供演示，盲测应使用独立保管的配置。

## 数据交接

每个场景下有三个目录。求解器只挂载 `public`，并把预测写入单独目录。预测冻结后，隔离的评测进程才能挂载 `truth`。生成配置和自检记录留在 `private`。同一账号下的只读权限只能防止误写，隔离要靠限制进程可见的目录。不要把整个采集根目录、生成器或配置挂给求解器。

| 文件 | 内容 |
| --- | --- |
| `public/calibration.json` | 版本 `flightlab.sim.v1`，相机编号、宽高、内参 K、畸变 dist、外参和曝光时长 |
| `public/frames.jsonl` | 每个计划时刻、每台相机一行，含 `camera_id`、`frame_id`、`timestamp_ns`、`dropped` 和 `image` |
| `public/images/<相机编号>/<六位帧号>.png` | 8 位单通道原图。`image` 相对于 `public`，丢帧时为 null，不补图 |
| `truth/markers.json` | `markers` 中每个点的唯一 `point_id`、机体系 `xyz_b_m` 与 `radius_m` |
| `truth/frames.jsonl` | 按 `camera_id` 和 `frame_id` 关联，含真实曝光中点 `t_mid_ns`、`R_wb`、`t_wb_m`、`points` |
| `private/config.json` | 本次实际使用的完整配置 |
| `private/checks.json` | 采集数量、可见点数和生成端数值差异 |

`frame_id` 从 0 开始。采集清单按帧号、再按相机列表顺序排列。丢帧保留计划行及对应几何真值，点标为不可见。

## 坐标和时间

长度用米，角度用弧度，时间戳为相对同一时基的整数纳秒。世界系由标定定义，使用固定的右手坐标系。教学示例取前、右、下，实拍场景以标定场地的坐标说明为准。机体系的原点由几何配置选定，正 X 指向机头，正 Y 指向右翼，正 Z 指向机腹。零姿态时两套轴平行。所有矩阵按行保存，公式采用列向量。

```text
R_wb = Rz(yaw) Ry(pitch) Rx(roll)
X_w  = R_wb X_b + t_wb_m
X_c  = R_cw X_w + t_cw_m
C_w  = -R_cw^T t_cw_m
```

相机系正 X 向右、正 Y 向下、正 Z 向前。相机位置为 `C_w`，两机基线是两中心的距离。改变 `R_cw` 调整朝向，给定新位置后用 `t_cw_m = -R_cw C_w` 重算平移。像面左上像素中心为 (0, 0)，右为 u 正向，下为 v 正向。画幅取 `[-0.5, width-0.5) × [-0.5, height-0.5)`。

`trajectory` 按 `t_ns` 严格递增。位置 `xyz_m` 和连续的 `rpy_rad` 分别采用三次 Hermite 插值，节点导数为 `v_m_s` 和 `rpy_rate_rad_s`。后者是滚转、俯仰、偏航角对时间的导数。跨过 ±π 时用连续角度，节点必须覆盖所有曝光的起止时间。

```text
timestamp_ns = start_ns + frame_id × period_ns
t_mid_ns     = timestamp_ns + offset_ns + round(时间抖动)
```

`jitter_ns` 是零均值高斯时间抖动的标准差。正偏移表示拍摄晚于名义时刻。`drop_frames` 是指定丢失的帧号，另可用 `drop_probability` 设置独立丢帧概率。NumPy 按 `[seed, 相机列表下标, 帧号, 随机流编号]` 生成独立序列，编号 0、1、2 分别对应抖动、丢帧和读出噪声。

## 飞机和成像

在 `aircraft.surfaces` 中用有序、共面、凸多边形拼出飞机。每个面填写名称、灰度 `dn` 和机体系顶点 `vertices_m`，头三个顶点不能共线。面从两侧都能挡光。可选的 `paint` 默认为 `both`，双面都能看到圆点。若只在一面涂点，按顶点右手顺序确定法向，选 `positive` 表示法向一侧，`negative` 表示另一侧。

无贴图时，黑点为贴在指定 `surface` 上的圆，必须完整落在面内，同一面的黑点不能重叠。`symmetric=true` 时仅填中线和正 Y 侧的点，生成器在同名面上镜像正 Y 点，编号追加 `_mirror`。需要非对称布局或左右机翼分属两个面时，设为 `false`，逐点给出坐标。

相机用上三角内参矩阵 K，畸变系数按 Brown 模型的 `[k1,k2,p1,p2,k3]` 排列。对每个像素中心反解畸变，求入射射线和机体各面的最近正深度交点。每个像素只取中心一条射线。无素材时，背景灰度为 110，黑点为 20。平面颜色恒定，未模拟光照散射或镜头散焦。

所有像素共用一个矩形曝光窗。`exposure_ns` 为窗宽，`samples` 为等分区间数，按各区间中点的灰度求平均。瞬时曝光或单次采样只取中点。模拟运动模糊时应同时设置正曝光时长和多个采样点。

- `occluders` 在像面固定灰度 130 的矩形，写作 `[左,上,右,下]`，右、下边界不包含在内。
- `glare` 采用像面亮斑，写作 `[u,v,半径,峰值]`。距离圆心 d 处叠加 `峰值 × max(0,1-d²/半径²)²`。
- `noise_dn` 为零均值高斯读出噪声的标准差。叠加亮斑和噪声后，像素取最近整数，正好一半时取偶数，再限制到 0 至 255。

## 怎样读可见性

`points` 中每项包含身份、世界坐标 `xyz_w_m` 和曝光中点连续像素坐标 `uv_px`。深度非正时像点为 null。运动模糊时中点投影可能偏离整段曝光的灰度重心。

`visible` 只表示中心可见。按优先顺序，`reason` 可为丢帧 `dropped`、相机后方 `behind_camera`、画外 `outside`、机体遮挡或未涂一侧 `self_occluded`、外部遮挡 `occluded`、可见 `visible`。亮斑覆盖中心时另记 `glare`，不据此判定中心被遮挡。

`support_runs` 给出曝光中点、遮挡裁切之后、叠加亮斑和噪声之前的圆点像素行段。每段为 `[v,u_start,u_end]`，包含起点，不包含终点。中心被挡住时，边缘仍可能露出。小到没有覆盖任何像素中心的圆点也可能在几何上可见。

自检使用 SciPy 重算轨迹和旋转，用 OpenCV 投影复核像点，另核对清单、遮挡行段和无扰动图像的黑点区域。`verify` 从归档配置重新成像，逐项比对清单、真值和解码后的原图。数值一致只能说明仿真内部吻合。

## 用原片建立机体

相机有实拍时钟时，在各机的 `timestamps_ns` 中逐帧填入严格递增的整数纳秒。各列表使用同一时间基准，长度等于 `frame_count`。有此字段的机位以列表替代等间隔时间公式，偏移和抖动仍叠加。各相机的本机时钟须先对齐。对齐首帧仅代表假设各机同时触发，不能据此推断绝对同步精度。

`photo_mesh.PhotoMesh` 接受一台相对于机体的纹理相机。先用独立标定和同名像点求三维剖面，再用 `solid` 将同尺寸的上下两层网格和四周连接起来。顶点数组的形状为 M×N×3。每一行代表一个剖面，同列顶点沿机翼或机身延伸。背面可以用另一张照片，`back_uv` 给出每个顶点的原图像素坐标。

```python
from photo_mesh import PhotoMesh

mesh = PhotoMesh(reference)
mesh.solid("wing", top, bottom, 100, 135, "front",
           back_texture="back", back_uv=reverse_pixels)
mesh.measure("wing", observations, "wing_")
aircraft = dict(texture_camera=reference, surfaces=mesh.faces,
                markers=mesh.markers, symmetric=False)
```

- `reference` 中的 `K` 和 `dist` 同采集相机。机体系坐标按 `X_c = R_cb X_b + t_cb_m` 变换到纹理相机。
- `observations` 每行是正面原片上的 u、v 和等面积半径，单位均为像素。`measure` 找到该面组最近的正深度交点，用投影在该点的局部面积倍率换算物理半径。漏拍处的深度依赖曲面建模假设。
- 在配置顶层设置 `assets.textures` 和 `assets.backgrounds`。前者把纹理名映射到图片，后者把每台相机的编号映射到同分辨率背景。两者均用配置目录内的相对路径和 8 位单通道图。复现所需的素材会随配置归档至 `private`。
- 每条像素射线按深度确定可见面。带 `texture` 的面使用标定投影取色，带 `uv_px` 的三角形按三维重心坐标插值纹理像素位置，两种方式都作双线性采样。多视角共用同一表面灰度，原片的明暗和反光不会随观察方向重新计算。
- 贴图保留所摄黑点的实际形状。其 `support_runs` 表示以三维圆心为球心、等面积半径为半径的球与同组表面的交集，经视线和外物遮挡裁切后的像素行段。它是几何近似，不能当作逐像素分割标注。实拍背景和未登记的纹理细节也可能出现黑色区域。

这些输入只供生成端使用。独立标定、机体模型、相机素材和生成真值均不随源码发布。

## 核对重建场景

```bash
python simulate.py scene runs/FIRST runs/SECOND --first-frame 0 20
```

`scene` 接受一段或多段同模型、同标定的 `generate` 采集，每段可指定一个起始帧号作为显示标签。模型由带贴图的三角面和逐点登记的黑点构成。浏览器需支持 WebGL 2。用桌面浏览器打开输出目录的 `scene.html`，左键拖动可连续转过机顶和机腹，右键横拖绕视线旋转，按住 Shift 拖动可平移。滚轮以指针为中心缩放，双击复位。触屏可用双指缩放、平移和旋转。机体默认按正投影显示，可切换到固定距离透视。机位图一直使用透视。点击画布后用方向键旋转，Q 和 E 绕视线转动，R 复位。画布外用方向键换帧，播放键按固定间隔慢放。缩略图仅供观察，测量使用原尺寸 PNG。

页面内嵌模型、标记坐标、机位、纹理和缩略图，可离线查看。它只供生成端核对，禁止随公开采集包发给求解端。

同一目录的 `aircraft.glb` 可在三维建模软件中打开，单位为米，机头朝 −Z、右翼朝 +X、上方为 +Y。它使用逐顶点的纹理坐标，供查看外形。原图生成会对每条像素射线重算交点和畸变投影。机体文件也只保存在生成端。

`cameras.html` 只内嵌各机仿真缩略图、画幅、机位名称、显示帧号和计划时刻，支持放大与切帧。它不含机体模型和姿态。

## 连续运动回放

在带有 C++17 编译器的 Linux 环境安装 `imageio-ffmpeg`，再使用带实拍纹理的网格配置生成无声 MP4。编译只在本次输出目录内进行。视频中的机位名称和时刻写在画面外。将输出目录的 `motion.html` 和 `motion.mp4` 放在一起，用浏览器打开前者可切换单机、同屏、慢放和逐帧查看。

```bash
python -m pip install imageio-ffmpeg==0.8.1
python simulate.py movie --config ../my_plane.json --step 4 --first-frame 0
```

- 相机需同画幅、瞬时曝光，每个机位使用独立的计划时刻和配置的时钟偏移。视频按首机的平均帧率播放，标签显示各机的计划时刻。每个显示像素的射线通过对应传感器像素块的中心。背景按面积平均缩小。
- `--step` 须同时整除原图宽高。单个视图宽度至少 460 像素，合成视频的宽高均须为偶数。选择视图大小时为标注留出空间。
- 该命令需要三角网格、机体纹理以及每台相机的实拍背景。所有顶点须在相机前方。动态遮挡、反光、噪声、曝光积分、时钟抖动和丢帧实验用 `generate`。视频压缩和显示采样会改变细节，测量只读无损原图。
