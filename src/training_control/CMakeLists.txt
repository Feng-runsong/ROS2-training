# 【文件职责】安装 ros2_control 参数、机器人模型与控制启动文件。
# 【调用时机】colcon build --symlink-install 时由 CMake 执行。
# 【输入与输出】config、launch、urdf 会复制到包 share 目录。
cmake_minimum_required(VERSION 3.8)
project(training_control)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY config launch urdf
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
