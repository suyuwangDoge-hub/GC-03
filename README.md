# GC-03：AX650 单海康视觉工程

本仓库整理当前智能救援机器人的**视觉部分**：海康原生 C++ 采图、HSV 颜色与几何识别、稳定目标跟踪、取料状态机、ROI2/ROI3 局部停靠、标定工具和 ROS 2 接口。适用平台是 AX650 ARM64、ROS 2 Humble，当前相机为 `MV-CA016-10UC / 00J67375798`。

当前流程使用一个海康相机；颜色识别不需要 YOLO 或 NPU 模型。导航、雷达驱动、地图和车体模型继续使用小电脑已有的 G 工程。当前电控串口由 G 独占，视觉调试可以单独运行，不能同时再启动 GC 的完整比赛控制入口。

## 先看这些文档

- [完整运行操作流程](docs/运行操作流程.md)：部署、构建、相机预览、HSV 识别、ROI/颜色标定、测试、退出与 G 接入。
- [参数说明](docs/参数说明.md)：每个配置项的单位、用途、影响和当前验证情况。
- [G 视觉适配说明](integration/G/README.md)：现有导航总控怎样调用视觉与动作接口。
- [性能与阶段识别](docs/性能与阶段识别.md)：本轮需求核对、旧帧处理、离线性能与待实机验证项目。
- [ROI 与转角标定记录](GC/docs/ROI与转角标定_20261214.md)：本次标注和像素换算的依据。
- [通信协议复核](GC/docs/通信协议复核_20261214.md)：当前 G 电控协议与 GC 留存扩展协议的区别。

## 代码放在哪里

仓库的 `GC/` 对应小电脑现有 `/root/GC/`，不是另起一套运行工程。`integration/G/` 仅保存视觉对接参考文件，不是完整的导航工作区，也不提供独立导航启动入口。

| 仓库路径 | 小电脑位置或用途 | 主要职责 |
|---|---|---|
| `GC/ros2_ws/src/gc_hik_camera/` | `/root/GC/ros2_ws/src/gc_hik_camera/` | C++ 调用海康 MVS SDK，连续采图，发布 `/hik/image_raw` |
| `GC/ros2_ws/src/gc_robot_control/gc_robot_control/vision_node.py` | 同上相对路径 | Python/OpenCV 做 HSV 物料检测、黑三角筛选和紫框/黑分隔线提取，发布观测 JSON |
| `GC/ros2_ws/src/gc_rescue/gc_rescue/core.py` | 同上相对路径 | 观测数据、物料选择规则与目标跟踪/平滑 |
| `GC/ros2_ws/src/gc_rescue/gc_rescue/mission.py` | 同上相对路径 | 旋转搜物料、像素纠偏、开爪接近、ROI1 停车复核、闭爪与取料状态机 |
| `GC/ros2_ws/src/gc_rescue/gc_rescue/docking_vision.py` | 同上相对路径 | 从紫边和内部黑细线计算左/右半区入口中点，提取前后横向紫边 |
| `GC/ros2_ws/src/gc_rescue/gc_rescue/docking.py` | 同上相对路径 | ROI2 横移对准、ROI3 直行停车；等待新图像和真实停稳反馈 |
| `GC/ros2_ws/src/gc_interfaces/` | `/root/GC/ros2_ws/src/gc_interfaces/` | ROS 2 消息、服务、动作定义，包括 `ExecuteMcuAction` |
| `GC/config/vision.yaml` | `/root/GC/config/vision.yaml` | 三个 ROI、HSV 阈值、黑三角约束、跟踪和停靠参数 |
| `GC/config/mission.yaml` | `/root/GC/config/mission.yaml` | 像素转角、接近速度、对准次数和启用条件 |
| `GC/tools/hik_roi_calibrator.py` | `/root/GC/tools/hik_roi_calibrator.py` | Windows/Linux 海康实时标注与颜色采样；保存时自动备份 |
| `integration/G/gc_link.py` | 对应现有 G 的 `rescue_navigation/scripts/gc_link.py` | 把视觉取料控制器接入 G，交接运动状态和物料任务 |
| `integration/G/field_motion.py` | G 内对应脚本，仅供参考 | 取料适配使用的短距运动、障碍与几何边界辅助 |
| `integration/G/rescue_match.py` | G 内对应脚本，仅供参考 | 总任务与视觉停靠衔接；当前电控/导航运行仍以板端完整 G 为准 |
| `integration/G/chassis_serial.py` | G 内对应脚本，仅供参考 | G 唯一串口入口及动作结果转换，包含 0.1° 小转角接收支持 |

`gc_robot_control` 中的 `mission_node.py` 保留 G 调用的 `McuActionPort` 等适配类。该包还留存独立总控、扩展串口桥和 OpenMV 兼容模块供接口与回归测试使用；它们不属于当前单海康启动流程。尤其 `gc_mcu_bridge` 的 `aa55_extended` 协议不能直接替代板端 G 的串口实现。

## 当前行为与标定值

| 项目 | 当前配置 |
|---|---|
| 图像尺寸、曝光 | `1440×1080`、手动 `20000 μs`；未接相机读回本次新曝光 |
| 软件提亮 | `image_processing.gamma=1.6, gain=1.0` 起调；标阈值工具可调，需重标五类颜色 |
| ROI1：取料停车复核 | `[333,823,1041,245]` |
| ROI2：半区入口中点入框 | `[634,373,312,690]` |
| ROI3：后端横向紫边停车 | `[359,625,928,125]` |
| 像素转角 | `pixel_to_deg=0.0310885`，`turn_sign=-1` |
| 单次纠偏与累计限制 | 按误差换算，`1°～10°`，最多 `7` 次；最小值按本次用户确认采用 1° |
| 直行接近 | 对准后只发直行；角度偏差超过 `3°`（约 `96.5` 原图像素）才停车重对准 |

ROI 使用原图坐标 `[x,y,宽,高]`，不能直接使用缩放窗口或带 MVS 界面的截图坐标。`vision.yaml` 为兼容标定工具采用 **JSON 语法**；参数注释放在 `_comments` 字段中，不要插入 `#` 或 `//`。

取料流程：首件 A 取绿块；放料后由海康核查绿块是否位于紫框内，通过后才解锁后续物料，失败继续 A。后续橙块优先 C，否则 B 选绿块/黑三角，拒绝蓝色危险物。物料组合违规优先处理。没有抬头/低头、夹爪内框和闭爪后的额外相机核查。

G 到本队对应入口前后，视觉根据所选半区中点横移至 ROI2，再直行至后端紫边进入 ROI3。停车并取得新停稳反馈后开爪；开爪完成作为本次放料结束，首件仍执行上述绿色核查。A/B 对应左半区，C 对应右半区。

识别按阶段执行：找/接近物料只识别四类物料；入口停靠只识别紫边和黑细线；首件核查只识别绿色和紫框；导航阶段暂停检测。默认 `perception_mode=auto` 跟随 `/mission/context`；无 G 的独立识别预览需显式设置 `materials` 或 `docking`。切阶段等待对应模式的新采图，不使用上一阶段结果。

## 视觉独立运行需要什么

- 已有的 ROS 2 Humble、C++ 编译器、colcon、Python 3、OpenCV、NumPy、PyYAML；GUI 标定还需 Tk、Pillow。
- 与 ARM64 系统匹配的海康 MVS SDK；现有板端路径为 `/root/GC/vendor/MVS`。厂商 SDK 不随源码仓库上传。
- 海康真实连接且未被 MVS、标定工具或另一采集节点独占。

视觉采集和识别可以独立于导航、电控运行。完整部署、编译和启动命令请按[运行操作流程](docs/运行操作流程.md)顺序执行，尤其要在改配置后同步安装目录，关闭标定窗口后再启动 ROS 相机节点。

获取源码（部署前先核对现场标定，仓库不会自动覆盖板端文件）：

```bash
git clone https://github.com/suyuwangDoge-hub/GC-03.git
cd GC-03
```

本机纯 Python 测试可在独立环境安装 `requirements-test.txt`，然后运行操作流程第 8 节的两组测试；Tk 来自 Python/系统安装，不通过该文件安装。

本轮性能/阶段/亮度回归为 **126 项通过、无跳过**。本机普通场景 p95 处理约 8.6～17.3 ms；极端噪点停靠仍超过 33.3 ms。新曝光的相机采集 FPS 和 AX650 速度尚待实测，详见[核对记录](docs/性能与阶段识别.md)。

## 验证与当前限制

2026-12-14 前一轮板端构建与测试通过：70 项核心库、11 项标定工具、31 项 G 隔离测试，共 112 项。相关测量与部署记录在 [docs/validation/](docs/validation/)；记录中的 SHA256 对应当时部署文件。本次整理补充注释与文档，并按用户确认将最小纠偏角配置为 1°，不宣称历史记录是新仓库的板端重测。串口字段仍按 0.1° 分辨率编码，与当前控制器的 1° 最小动作设置是两回事。

像素系数根据用户提供的 5° 往返截图估算，尚不能替代实际小角度执行精度、取料收敛与投放验证。原有 `arming` 开关保持关闭；ROI 几何合法也不等于实车运动已验收。

仓库不包含地图、雷达 SDK、YALIO、车体网格、模型权重、编译产物、串口日志、SSH 密码或密钥。当前发布与运行记录见 [发布验证记录](docs/发布验证记录.md)。
工创赛智能救援赛道海康版
