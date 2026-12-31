# 【文件职责】编译 Gazebo C++ 吸盘插件并安装 Python 场地库。
# 【调用时机】colcon build --symlink-install 时由 CMake 执行。
# 【输入与输出】查找 Gazebo 与 ROS C++ 依赖，构建共享库，安装标签、配置与 training_sim Python 包。
cmake_minimum_required(VERSION 3.16)
project(training_sim)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(gz_plugin_vendor REQUIRED)
find_package(gz-plugin REQUIRED COMPONENTS register)
find_package(gz_sim_vendor REQUIRED)
find_package(gz-sim REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)

# 编译共享库，由 Gazebo 运行时加载，不单独执行。
add_library(training_suction_system SHARED src/suction_system.cpp)
target_compile_features(training_suction_system PRIVATE cxx_std_17)
target_link_libraries(training_suction_system gz-sim::gz-sim gz-plugin::register)
ament_target_dependencies(training_suction_system rclcpp std_msgs std_srvs)

install(TARGETS training_suction_system LIBRARY DESTINATION lib)
install(DIRECTORY config assets DESTINATION share/${PROJECT_NAME})
# 同时安装场地 Python 模块，使 launch 可 import。
ament_python_install_package(${PROJECT_NAME})
ament_package()
