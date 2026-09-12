#!/bin/sh
ExectionFile=motion_energy  #可执行文件的名字

cmake -B build
cmake --build build          #构建
mv ./build/$ExectionFile ./  #移动可执行文件
rm -rf build/                #删除构建文件夹
./$ExectionFile              #执行  

