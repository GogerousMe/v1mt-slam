cmake_minimum_required(VERSION 2.8.8)
project(visual-wheel-imu-PJ)
set(CMAKE_BUILD_TYPE Debug)

add_compile_options(-std=c++14)

# Set path
set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} ${CMAKE_SOURCE_DIR}/cmake)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/lib)
set(EXECUTABLE_OUTPUT_PATH ${PROJECT_SOURCE_DIR}/bin)

# Third party dependencies
find_package(Eigen3  REQUIRED)
find_package(Glog REQUIRED)
find_package(OpenCV 3 REQUIRED)
find_package(Ceres REQUIRED)
find_package(Pangolin REQUIRED)

include_directories(${EIGEN3_INCLUDE_DIR}
${GLOG_INCLUDE_DIR}
${CERES_INCLUDE_DIRS}
${Pangolin_INCLUDE_DIRS}
${OpenCV_INCLUDE_DIRS} ${OpenCV_INCLUDE_DIRS}/opencv4   # 针对 OpenCV 4.x 版本的一种兼容写法
include
)


# GeographicLib UTM或**至ENU坐标系  
set(GeoGraphic_DIR ${PROJECT_SOURCE_DIR}/Thirdparty/GeographicLib)
include_directories(${GeoGraphic_DIR}/include)
link_directories(${GeoGraphic_DIR}/build)   # 添加包含动态库的目录

# Make library
file(GLOB_RECURSE ALL_HEADER_FILES
    ${PROJECT_SOURCE_DIR}/include/*.h
)
file(GLOB_RECURSE ALL_SRC_FILES
    ${PROJECT_SOURCE_DIR}/src/*.cpp
)

add_library(${PROJECT_NAME} SHARED ${ALL_SRC_FILES})
target_link_libraries(${PROJECT_NAME} 
    ${OpenCV_LIBS} 
    ${CERES_LIBRARIES} 
    ${Pangolin_LIBRARIES}
    ${GLOG_LIBRARIES}
    ${PROJECT_SOURCE_DIR}/Thirdparty/GeographicLib/build/libGeograph.so
)


add_executable(RunCQUData app/RunCQUData.cpp)
target_link_libraries(RunCQUData ${PROJECT_NAME})

add_executable(RunKAISATData app/RunKAISATData.cpp)
target_link_libraries(RunKAISATData ${PROJECT_NAME})
