#!/usr/bin/env python
import rosbag
from sensor_msgs.msg import Imu
import sys
def calculate_imu_bias(bag_file_path):
    # 初始化偏置变量
    bias_x, bias_y, bias_z = 0.0, 0.0, 0.0
    count = 0  # 初始化计数器

    # 打开并读取bag文件
    with rosbag.Bag(bag_file_path, 'r') as bag:
        # 遍历bag文件中所有消息
        for topic, msg, t in bag.read_messages():
            # 检查消息类型是否为Imu
                # 累加陀螺仪数据
                bias_x += msg.angular_velocity.x
                bias_y += msg.angular_velocity.y
                bias_z += msg.angular_velocity.z
                count += 1  # 增加计数器

    # 检查是否有足够的数据来计算偏置
    if count > 0:
        # 计算均值作为偏置
        bias_x /= count
        bias_y /= count
        bias_z /= count
        print(f"Calculated Gyroscope Bias: ({bias_x:.3f}, {bias_y:.3f}, {bias_z:.3f})")
    else:
        print("No IMU data found in the bag file.")
    
    return count, bias_x, bias_y, bias_z  # 返回计算结果

if __name__ == '__main__':
    # 检查命令行参数中是否提供了bag文件路径
    if len(sys.argv) > 1:
        bag_file_path = sys.argv[1]
    else:
        print("Usage: python calculate_imu_bias.py <path_to_bag_file>")
        sys.exit(1)

    # 调用函数并获取结果
    result = calculate_imu_bias(bag_file_path)
    if result:
        count, bias_x, bias_y, bias_z = result
        print(f"Calculated Gyroscope Bias: ({bias_x:.3f}, {bias_y:.3f}, {bias_z:.3f}) based on {count} messages.")
