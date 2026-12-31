# 【文件职责】安装 Gazebo Launch 文件供 ros2 launch 查找。
# 【调用时机】colcon build --symlink-install 时由 CMake 执行。
# 【输入与输出】ament_cmake 构建工具；安装 launch。
cmake_minimum_required(VERSION 3.16)
project(training_bringup)

find_package(ament_cmake REQUIRED)

install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})
ament_package()
