cmake_minimum_required(VERSION 2.8.3)
project(map_path_planner)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  std_msgs
  nav_msgs
  sensor_msgs
  geometry_msgs
  cv_bridge
  image_transport
)

find_package(OpenCV REQUIRED)

catkin_package(
  CATKIN_DEPENDS
    roscpp
    std_msgs
    nav_msgs
    sensor_msgs
    geometry_msgs
    cv_bridge
    image_transport
)

include_directories(
  ${catkin_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
)

# 地图加载节点
add_executable(map_load src/map_load.cpp)
target_link_libraries(map_load
  ${catkin_LIBRARIES}
  ${OpenCV_LIBRARIES}
)

# 路径规划节点
add_executable(path_planner src/path_planner.cpp)
target_link_libraries(path_planner
  ${catkin_LIBRARIES}
  ${OpenCV_LIBRARIES}
)

# 覆盖路径规划节点(仅最大连通域)
add_executable(coverage_planner src/coverage_planner.cpp)
target_link_libraries(coverage_planner
  ${catkin_LIBRARIES}
  ${OpenCV_LIBRARIES}
)

# 全覆盖路径规划节点(所有连通域, 弓字+回字)
add_executable(full_cover_planner src/full_cover_planner.cpp)
target_link_libraries(full_cover_planner
  ${catkin_LIBRARIES}
  ${OpenCV_LIBRARIES}
)
