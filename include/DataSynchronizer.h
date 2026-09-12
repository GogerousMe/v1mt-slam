#pragma once

#include <MeasureType.h>

namespace WPJ {
namespace DataSynchronizer {

class Synchronizer {
public:
    Synchronizer(const int max_wheel_buffer_length = 500, 
                const int max_image_buffer_length = 10,
                const int max_imu_buffer_length = 500);

    bool FeedWheelData(const WheelDataConstPtr& wheel_data, 
                       std::vector<WheelDataConstPtr>* wheel_data_vec,
                       MonoImageDataConstPtr* mono_image_data);
    
    void FeedMonoImageData(const MonoImageDataConstPtr& mono_image_data);

    void FeedImuData(const ImuDataConstPtr &imu_data);

    bool InterpolateWheelData(const WheelData& prev_wheel,      // 上一时刻wheel数据
                                 const WheelData& next_wheel,   // next时刻
                                 const double inter_timestamp,          // 要插值的时间戳
                                 WheelData* inter_wheel);

    bool CollectWheelDataBetweenTimes(const std::deque<WheelDataConstPtr>& wheel_buffer, 
                                       const double start_time, const double end_time, 
                                       std::vector<WheelDataConstPtr>* wheels);                             

    double findClosestIMUData(const std::deque<ImuDataConstPtr> &imu_buffer_, double targetTimestamp);


private:
    int max_wheel_buffer_length_;   // 1000
    int max_imu_buffer_length_;   // 1000
    int max_image_buffer_length_;   // 10
    double last_image_timestamp_;

    // 利用队列来存储 轮速计和图像message
    std::deque<WheelDataConstPtr> wheel_buffer_;
    std::deque<MonoImageDataConstPtr> image_buffer_;
public:
    std::deque<ImuDataConstPtr> imu_buffer_;

};

}  // namespace DataSynchronizer
}  // namespace WPJ