#1.设置最低的版本号
cmake_minimum_required(VERSION 3.0)

#2.设置项目名称
set(PROJECTNAME Simulation)
set(CARLSIM_INSTALL_DIR /usr/local)
set(CARLSIM_INC_DIR ${CARLSIM_INSTALL_DIR}/include) #carlsim6 的头文件位置
set(CARLSIM_LIB_DIR ${CARLSIM_INSTALL_DIR}/lib)     #carlsim6 的库文件位置
set(CUDA_PATH /usr/local/cuda-11.4)                 
#3.设置可执行文件的名称
PROJECT(${PROJECTNAME})

#4.可执行程序
add_executable(SaveSimulation src/v1toCDS1_SaveSimulation.cpp)
add_executable(LoadSimulation src/v1toCDS1_LoadSimulation.cpp)
add_executable(VisualizeSpike src/visualize_spike.cpp)

find_package(OpenCV REQUIRED)


#5.设置头文件的搜索路径
include_directories(${PROJECTNAME}
	${CARLSIM_INC_DIR}
	${CUDA_PATH}/include
	${CARLSIM_INSTALL_DIR}/inc	#motion_energy.h
	/opt/CARL/ME/inc
	#/usr/local/cuda-11.4/samples/common/inc	
	#./inc
	#/usr/local/cuda-11.4/targets/x86_64-linux/include/
	${OpenCV_INCLUDE_DIRS}
	)

#6.添加链接库文件
target_link_libraries( SaveSimulation  PRIVATE
	${CARLSIM_LIB_DIR}/libcarlsim.so
	${CARLSIM_LIB_DIR}/libcarlsim-stopwatch.so
	#	${CARLSIM_LIB_DIR}/libcarlsim-kernel-cuda.so
	${CARLSIM_INSTALL_DIR}/lib/libME.a.0.3.0
	#${CARLSIM_LIB_DIR}/libcarlsim-visual-stimulus.so
	${CARLSIM_LIB_DIR}/libcarlsim-simple-weight-tuner.so
	${CARLSIM_LIB_DIR}/libcarlsim-spike-generators.so
	${CUDA_PATH}/lib64/libcurand.so
	${CUDA_PATH}/lib64/libcudart.so
	/home/cccchuaaaa/git/CARLsim6/libcarlsim.so.6.1.0
	/home/cccchuaaaa/git/CARLsim6/tools/visual_stimulus/libcarlsim-visual-stimulus.so

	#./lib/libmtrand.so

		)

target_link_libraries( LoadSimulation  PRIVATE
	${CARLSIM_LIB_DIR}/libcarlsim.so
	${CARLSIM_LIB_DIR}/libcarlsim-stopwatch.so
	#	${CARLSIM_LIB_DIR}/libcarlsim-kernel-cuda.so
	${CARLSIM_INSTALL_DIR}/lib/libME.a.0.3.0
	#${CARLSIM_LIB_DIR}/libcarlsim-visual-stimulus.so
	${CARLSIM_LIB_DIR}/libcarlsim-simple-weight-tuner.so
	${CARLSIM_LIB_DIR}/libcarlsim-spike-generators.so
	${CUDA_PATH}/lib64/libcurand.so
	${CUDA_PATH}/lib64/libcudart.so
	/home/cccchuaaaa/git/CARLsim6/libcarlsim.so.6.1.0
	/home/cccchuaaaa/git/CARLsim6/tools/visual_stimulus/libcarlsim-visual-stimulus.so
	${OpenCV_LIBS}
	#./lib/libmtrand.so
		)

target_link_libraries( VisualizeSpike PRIVATE
	${OpenCV_LIBS}

		)
