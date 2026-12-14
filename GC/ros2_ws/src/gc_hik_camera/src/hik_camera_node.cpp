#include <algorithm>
#include <chrono>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <MvCameraControl.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/bool.hpp>

class HikCameraNode final : public rclcpp::Node {
public:
  HikCameraNode() : Node("hik_camera") {
    // 选机序列号（字符串）：空串仅在恰好一台相机时自动选择；多相机必须明确指定。
    // 当前标定相机为 00J67375798；本节点读取 ROS 参数，不会自动读取 vision.yaml 的 camera 字段。
    serial_number_ = declare_parameter<std::string>("serial_number", "");
    // 图像坐标系名；需与系统 TF/显示一致。改名不会生成相机外参，也不改变像素坐标。
    frame_id_ = declare_parameter<std::string>("frame_id", "camera_optical_frame");
    // 手动曝光（μs）：40000=40ms，已有读回记录；调大更亮/更易拖影并限制帧率，调小更暗。
    // 大于 0 才关闭自动曝光并设置该值；小于等于 0 保留相机现有曝光。换曝光后应重新复核 HSV 阈值。
    exposure_us_ = declare_parameter<double>("exposure_us", 40000.0);
    // 增益（dB）：-1 保留相机当前值，>=0 才写 Gain；调大变亮也更易放大噪声。
    // 此处未改 GainAuto，是否可写/实际生效取决于 SDK 与相机设置，不能把请求值当作读回值。
    gain_db_ = declare_parameter<double>("gain_db", -1.0);
    image_pub_ = create_publisher<sensor_msgs::msg::Image>("/hik/image_raw", rclcpp::SensorDataQoS());
    ready_pub_ = create_publisher<std_msgs::msg::Bool>("/gc/camera/ready", 10);
    // 采图轮询周期（ms）：调小更频繁检查且 CPU 开销更大，调大增加调度等待；不是相机实际帧周期。
    timer_ = create_wall_timer(std::chrono::milliseconds(5), [this]() { poll(); });
    RCLCPP_INFO(get_logger(), "Hikrobot MVS camera node started; serial='%s'",
                serial_number_.c_str());
  }

  ~HikCameraNode() override { close_camera(); }

private:
  std::string serial_number_;
  std::string frame_id_;
  double exposure_us_;
  double gain_db_;
  void *handle_{nullptr};
  bool grabbing_{false};
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr image_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr ready_pub_;
  rclcpp::TimerBase::SharedPtr timer_;
  std::chrono::steady_clock::time_point next_open_{};

  static std::string device_serial(const MV_CC_DEVICE_INFO *info) {
    if (!info) return {};
    const unsigned char *text = nullptr;
    if (info->nTLayerType == MV_GIGE_DEVICE)
      text = info->SpecialInfo.stGigEInfo.chSerialNumber;
    else if (info->nTLayerType == MV_USB_DEVICE)
      text = info->SpecialInfo.stUsb3VInfo.chSerialNumber;
    if (!text) return {};
    return std::string(reinterpret_cast<const char *>(text));
  }

  void publish_ready(bool ready) {
    std_msgs::msg::Bool msg;
    msg.data = ready;
    ready_pub_->publish(msg);
  }

  void open_camera() {
    MV_CC_DEVICE_INFO_LIST devices{};
    const int result = MV_CC_EnumDevices(MV_GIGE_DEVICE | MV_USB_DEVICE, &devices);
    if (result != MV_OK || devices.nDeviceNum == 0) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000,
                            "No Hikrobot camera found (MVS status 0x%x)", result);
      return;
    }
    MV_CC_DEVICE_INFO *selected = nullptr;
    for (unsigned int i = 0; i < devices.nDeviceNum; ++i) {
      auto *candidate = devices.pDeviceInfo[i];
      if (!candidate) continue;
      if (serial_number_.empty()) {
        if (devices.nDeviceNum == 1) selected = candidate;
      } else if (device_serial(candidate) == serial_number_) {
        selected = candidate;
        break;
      }
    }
    if (!selected) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000,
          "Set serial_number when zero or multiple cameras match; devices=%u", devices.nDeviceNum);
      return;
    }
    int status = MV_CC_CreateHandle(&handle_, selected);
    if (status == MV_OK) status = MV_CC_OpenDevice(handle_, MV_ACCESS_Exclusive, 0);
    // 连续采图关闭外触发；此配置与手动曝光配套，勿将触发枚举数字误当作时间单位。
    if (status == MV_OK) status = MV_CC_SetEnumValue(handle_, "TriggerMode", MV_TRIGGER_MODE_OFF);
    if (status == MV_OK && exposure_us_ > 0.0)
      status = MV_CC_SetEnumValue(handle_, "ExposureAuto", 0);
    if (status == MV_OK && exposure_us_ > 0.0)
      status = MV_CC_SetFloatValue(handle_, "ExposureTime", exposure_us_);
    if (status == MV_OK && gain_db_ >= 0.0)
      status = MV_CC_SetFloatValue(handle_, "Gain", gain_db_);
    if (status == MV_OK) status = MV_CC_StartGrabbing(handle_);
    if (status != MV_OK) {
      RCLCPP_ERROR(get_logger(), "MVS camera open/start failed: 0x%x", status);
      close_camera();
      return;
    }
    grabbing_ = true;
    RCLCPP_INFO(get_logger(), "Hikrobot camera opened: %s; exposure=%.0f us",
                device_serial(selected).c_str(), exposure_us_);
  }

  void close_camera() {
    if (handle_) {
      if (grabbing_) MV_CC_StopGrabbing(handle_);
      grabbing_ = false;
      MV_CC_CloseDevice(handle_);
      MV_CC_DestroyHandle(handle_);
      handle_ = nullptr;
    }
  }

  void poll() {
    if (!handle_) {
      const auto now = std::chrono::steady_clock::now();
      if (now >= next_open_) {
        // 打开失败后的重试间隔（秒）：调大降低重试开销，调小更快恢复但产生更多枚举/错误日志。
        next_open_ = now + std::chrono::seconds(2);
        open_camera();
      }
      publish_ready(false);
      return;
    }

    MV_FRAME_OUT frame{};
    // 单次 SDK 等帧上限（ms）：10ms 不是曝光时间；调大会延长本次回调阻塞，调小更易短暂取不到帧。
    const int status = MV_CC_GetImageBuffer(handle_, &frame, 10);
    if (status != MV_OK || !frame.pBufAddr) {
      publish_ready(false);
      return;
    }
    const auto width = frame.stFrameInfo.nWidth;
    const auto height = frame.stFrameInfo.nHeight;
    std::vector<unsigned char> rgb(static_cast<size_t>(width) * height * 3);
    MV_CC_PIXEL_CONVERT_PARAM convert{};
    convert.nWidth = width;
    convert.nHeight = height;
    convert.pSrcData = frame.pBufAddr;
    convert.nSrcDataLen = frame.stFrameInfo.nFrameLen;
    convert.enSrcPixelType = frame.stFrameInfo.enPixelType;
    convert.enDstPixelType = PixelType_Gvsp_RGB8_Packed;
    convert.pDstBuffer = rgb.data();
    convert.nDstBufferSize = static_cast<unsigned int>(rgb.size());
    const int converted = MV_CC_ConvertPixelType(handle_, &convert);
    MV_CC_FreeImageBuffer(handle_, &frame);
    if (converted != MV_OK) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000,
                            "MVS RGB conversion failed: 0x%x", converted);
      publish_ready(false);
      return;
    }

    sensor_msgs::msg::Image msg;
    msg.header.stamp = now().to_msg();
    msg.header.frame_id = frame_id_;
    msg.width = width;
    msg.height = height;
    msg.encoding = "rgb8";
    msg.is_bigendian = 0;
    msg.step = width * 3;
    msg.data.assign(rgb.begin(), rgb.end());
    image_pub_->publish(msg);
    publish_ready(true);
  }
};

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<HikCameraNode>());
  rclcpp::shutdown();
  return 0;
}
