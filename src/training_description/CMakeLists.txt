# 【文件职责】安装本体和传感器 Xacro 模型。
# 【调用时机】colcon build --symlink-install 时由 CMake 执行。
# 【输入与输出】urdf 目录被上游启动文件读取。
cmake_minimum_required(VERSION 3.16)
project(training_description)

find_package(ament_cmake REQUIRED)

install(DIRECTORY urdf DESTINATION share/${PROJECT_NAME})
ament_package()
