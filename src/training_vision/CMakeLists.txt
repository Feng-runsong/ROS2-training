cmake_minimum_required(VERSION 3.8)
project(training_vision)

find_package(ament_cmake REQUIRED)

install(
  PROGRAMS scripts/detect_cargo.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME detect_cargo
)

install(
  DIRECTORY models
  DESTINATION share/${PROJECT_NAME}
)

install(PROGRAMS scripts/locate_cargo.py DESTINATION lib/${PROJECT_NAME} RENAME locate_cargo)

install(PROGRAMS scripts/align_cargo.py DESTINATION lib/${PROJECT_NAME} RENAME align_cargo)
install(PROGRAMS scripts/return_home.py DESTINATION lib/${PROJECT_NAME} RENAME return_home)
install(FILES scripts/local_navigation.py scripts/vision_runner.py DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})

ament_package()
