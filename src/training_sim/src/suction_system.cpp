// 【文件职责】Gazebo 吸盘插件的 C++ 实现，模拟物理密封、附着及释放物资。
// 【调用时机】机器人 Xacro 加载本插件，Gazebo 创建实体时调用 Configure；每次仿真更新调用 PreUpdate。
// 【输入与输出】接收 /suction/set 开关服务，几何核验通过后构造可拆卸固定关节；发布 /suction/sealed 反馈。
#include <cmath>
#include <memory>

#include <gz/common/Console.hh>
#include <gz/plugin/Register.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Util.hh>
#include <gz/sim/components/DetachableJoint.hh>
#include <gz/sim/components/Model.hh>
#include <gz/sim/components/Name.hh>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_srvs/srv/set_bool.hpp>

namespace training_sim
{
using gz::sim::Entity;
using gz::sim::EntityComponentManager;
using gz::sim::kNullEntity;

class SuctionSystem final : public gz::sim::System, public gz::sim::ISystemConfigure,
  public gz::sim::ISystemPreUpdate
{
public:
  // 插件只初始化一次：找到 suction_tip、建立 ROS C++ 节点与服务、密封发布者和 executor。
  void Configure(
    const Entity & robot, const std::shared_ptr<const sdf::Element> &,
    EntityComponentManager & ecm, gz::sim::EventManager &) override
  {
    tip_ = gz::sim::Model(robot).LinkByName(ecm, "suction_tip");
    if (tip_ == kNullEntity) {
      gzerr << "SuctionSystem requires the suction_tip link to be preserved\n";
      return;
    }
    context_ = std::make_shared<rclcpp::Context>();
    context_->init(0, nullptr);
    const auto options = rclcpp::NodeOptions()
      .context(context_).append_parameter_override("use_sim_time", true);
    node_ = std::make_shared<rclcpp::Node>("training_suction", options);
    // 密封反馈保留最后一条消息，新启动的验收节点也能立即获得当前状态。
    sealed_ = node_->create_publisher<std_msgs::msg::Bool>(
      "/suction/sealed", rclcpp::QoS(1).transient_local());
    service_ = node_->create_service<std_srvs::srv::SetBool>(
      "/suction/set",
      [this](std_srvs::srv::SetBool::Request::SharedPtr request,
      std_srvs::srv::SetBool::Response::SharedPtr response) {
        // 服务只切换吸盘开关，实际密封须在仿真更新中检查几何条件。
        enabled_ = request->data;
        response->success = true;
        response->message = enabled_ ? "Suction enabled" : "Suction disabled";
      });
    rclcpp::ExecutorOptions executor_options;
    executor_options.context = context_;
    executor_ = std::make_unique<rclcpp::executors::SingleThreadedExecutor>(executor_options);
    executor_->add_node(node_);
    publish_sealed(false);
  }

  // 仿真每步更新处理 ROS 请求；暂停时不改物理实体。
  void PreUpdate(const gz::sim::UpdateInfo & info, EntityComponentManager & ecm) override
  {
    if (!node_) {
      return;
    }
    executor_->spin_some();
    if (info.paused) {
      return;
    }

    // 如果关闭吸盘或连接失效，移除旧固定关节，发布未密封状态。
    if (joint_ != kNullEntity &&
      (!enabled_ || !ecm.HasEntity(joint_) || !ecm.HasEntity(block_link_)))
    {
      if (ecm.HasEntity(joint_)) {
        ecm.RequestRemoveEntity(joint_);
      }
      joint_ = kNullEntity;
      block_link_ = kNullEntity;
      publish_sealed(false);
    }
    if (!enabled_ || joint_ != kNullEntity) {
      return;
    }

    // 开启但尚未密封才遍历候选物资；只有满足实际箱顶几何才建立附着。
    block_link_ = find_block(ecm);
    if (block_link_ == kNullEntity) {
      return;
    }

    // 密封成功后用 Gazebo 可拆卸固定关节连接吸盘与物资，随机械臂运动。
    joint_ = ecm.CreateEntity();
    ecm.CreateComponent(
      joint_, gz::sim::components::DetachableJoint({tip_, block_link_, "fixed"}));
    publish_sealed(true);
  }

private:
  // 只扫描名称以 cargo_ 开头的箱体，找一个满足 can_seal 的 body link。
  Entity find_block(const EntityComponentManager & ecm) const
  {
    using gz::sim::components::Model;
    using gz::sim::components::Name;
    const auto tip_pose = gz::sim::worldPose(tip_, ecm);
    Entity candidate = kNullEntity;
    ecm.Each<Model, Name>(
      [&](const Entity & model, const Model *, const Name * name) {
        if (name->Data().rfind("cargo_", 0) != 0) {
          return true;
        }
        const auto link = gz::sim::Model(model).LinkByName(ecm, "body");
        if (link != kNullEntity && can_seal(tip_pose, gz::sim::worldPose(link, ecm))) {
          candidate = link;
          return false;
        }
        return true;
      });
    return candidate;
  }

  // 物理密封判据：吸盘法向近似与箱顶法向相反，夹角余弦小于 -0.98；间隙 1~13 mm，吸盘完整落在上表面。
  static bool can_seal(const gz::math::Pose3d & tip_pose, const gz::math::Pose3d & block_pose)
  {
    constexpr double half_block = 0.10;
    constexpr double pad_radius = 0.029;
    constexpr double minimum_gap = 0.001;
    constexpr double maximum_gap = 0.013;
    constexpr double minimum_normal_alignment = 0.98;

    // 将吸盘口转换到箱体局部坐标系，检查法向夹角、顶面间隙及吸盘覆盖范围。
    const auto tip_local = block_pose.Rot().RotateVectorReverse(tip_pose.Pos() - block_pose.Pos());
    const auto tip_normal = tip_pose.Rot().RotateVector(gz::math::Vector3d::UnitX);
    const auto top_normal = block_pose.Rot().RotateVector(gz::math::Vector3d::UnitZ);
    const double gap = tip_local.Z() - half_block;

    // Leave a small gap so the detachable joint does not fight interpenetrating collisions.
    return tip_normal.Dot(top_normal) < -minimum_normal_alignment &&
           gap >= minimum_gap && gap <= maximum_gap &&
           std::abs(tip_local.X()) <= half_block - pad_radius &&
           std::abs(tip_local.Y()) <= half_block - pad_radius;
  }

  // 向 ROS 发布真实物理连接状态；服务确认开关请求不等同于密封成功。
  void publish_sealed(bool value)
  {
    std_msgs::msg::Bool message;
    message.data = value;
    sealed_->publish(message);
  }

  Entity tip_{kNullEntity};
  Entity block_link_{kNullEntity};
  Entity joint_{kNullEntity};
  bool enabled_{false};
  rclcpp::Context::SharedPtr context_;
  rclcpp::Node::SharedPtr node_;
  std::unique_ptr<rclcpp::executors::SingleThreadedExecutor> executor_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr sealed_;
  rclcpp::Service<std_srvs::srv::SetBool>::SharedPtr service_;
};

}  // namespace training_sim

// Gazebo 插件注册宏，声明插件支持 Configure 和 PreUpdate 接口。
GZ_ADD_PLUGIN(
  training_sim::SuctionSystem, gz::sim::System, gz::sim::ISystemConfigure,
  gz::sim::ISystemPreUpdate)
