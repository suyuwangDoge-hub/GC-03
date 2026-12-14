# 现有 G 工程的视觉接入参考

这里的四个 Python 文件来自当前已部署的 G 视觉对接版本，供核对与维护；这里不包含导航工作区的 CMake、地图、车体模型、雷达或 YALIO，也不能在本目录运行完整 G。

板端原脚本目录是 `/root/G/rescue_ws/src/rescue_navigation/scripts/`。现有小电脑已完成本次 ROI/小转角/直行接近接入；日常标定主要修改 `/root/GC/config/vision.yaml` 和 `mission.yaml`，不需要反复复制这些参考文件。

| 文件 | 作用 |
|---|---|
| `gc_link.py` | 调用 GC 的 `MissionController`、`Tracker`，把视觉取料状态、实测停稳、离散动作结果接入 G |
| `field_motion.py` | 上述适配使用的短距运动和边界辅助；保留当前调用依赖，不能单独当导航驱动 |
| `rescue_match.py` | G 的视觉取料/入口到达/ROI 停靠/首件核查衔接；仍依赖板端完整导航包 |
| `chassis_serial.py` | 唯一电控串口所有者；提供 `/gc/mcu/execute_action`，接受最小 100 毫度并量化到 0.1°，观察本次 TURNING→DONE+停稳 |

当前 G 的 `match.launch.py` 已会启动 `gc_hik_camera` 和 `gc_vision`，并把 `/root/GC/config/vision.yaml` 传给视觉与任务适配器。`start_camera:=false` 只省略相机、仍启动视觉；`start_gc:=false` 同时省略二者，需要外部预先提供。

本轮阶段识别同时更新了本目录 `rescue_match.py`、GC 的 `perception.py` 和 `vision_node.py`，需要一起合入并重启。G 通过 `/mission/context` 发送阶段，视觉默认 `auto` 按阶段切换；G 等待正确 `perception_mode` 且采集时间晚于模式切换的新观测，等待时输出零速。取料仅物料，停靠仅紫边/黑细线，首件核查仅绿块/紫框，导航时 idle。动作结果与导航事件保留原处理方式。

相机节点、GC launch、标定器和配置的默认曝光均改为 **20000 μs**。板端 G 的 launch 文件未收录本仓库；如果它显式写了 `exposure_us=40000`，须在部署时同步改为 20000，否则会覆盖新节点默认值。当前未连接设备，未改板端文件；本地旧的 `exposure_actual_us=40000` 是历史读回。

本仓库可在没有 G 的情况下独立预览和识别；实际动作只在板端完整 G 接口下执行，不启动 GC 的 `gc_mcu_bridge` 或完整 `rescue.launch.py`。扩展 `0x10/0x15` 桥与 G 当前 `0x05/0x81` 状态布局不同，详见[协议复核](../../GC/docs/通信协议复核_20261214.md)。

只读核对示例（在已加载板端工作区环境的终端）：

```bash
ros2 topic info /hik/image_raw
ros2 topic echo /gc/vision/ready --once
ros2 topic echo /gc/vision/observations --once
ros2 action info /gc/mcu/execute_action
ros2 topic echo /mission/context --once
```

不要用手工发布动作目标来验证纯视觉接线。运行与退出流程见[视觉操作流程](../../docs/运行操作流程.md)。
