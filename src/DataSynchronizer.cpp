#include <DataSynchronizer.h>
#include <glog/logging.h>  


namespace WPJ {
namespace DataSynchronizer {

// 构造函数
Synchronizer::Synchronizer(const int max_wheel_buffer_length, 
                            const int max_image_buffer_length,
                            const int max_imu_buffer_length)
    : max_wheel_buffer_length_(max_wheel_buffer_length),  // 初始化最大轮子数据缓冲区长度1000
      max_image_buffer_length_(max_image_buffer_length),  // 初始化最大图像数据缓冲区长度10
      max_imu_buffer_length_(max_imu_buffer_length),
      last_image_timestamp_(-1.) { }  // 初始化最后图像时间戳为负值


/**
 * @brief  到达一个新的image，收集两帧间的wheel数据，并且对两帧附近数据插值，然后取进行后续处理；否则返回，接着插入wheel数据
 *
 * @param [in] wheel_data   一个轮速数据指针WheelDataConstPtr
 * @param [in out] wheel_data_segment   轮速数据区间
 * @param [in] mono_image_data   图像数据指针（*mono_image_data = image_buffer_.front();  ）
 *
 * @return bool
 */
bool Synchronizer::FeedWheelData(const WheelDataConstPtr& wheel_data, 
                                           std::vector<WheelDataConstPtr>* wheel_data_segment,
                                           MonoImageDataConstPtr* mono_image_data) {
    assert(wheel_data != nullptr);  
    assert(wheel_data_segment != nullptr);  // 断言检查输出的轮子数据段指针不为空
    assert(mono_image_data != nullptr);  

    // 拒绝回滚
    if (!wheel_buffer_.empty() && wheel_data->timestamp <= wheel_buffer_.back()->timestamp) {
        LOG(ERROR) << "[FeedWheelData]: Wheel timestamp rolling back!";  // 记录错误日志
        return false;
    }

    // 将轮子数据添加到轮子数据缓冲区
    wheel_buffer_.push_back(wheel_data);
    
    // 如果轮子数据缓冲区长度超过设定的最大值，则裁剪缓冲区
    if (wheel_buffer_.size() > max_wheel_buffer_length_) {
        wheel_buffer_.pop_front();
    }

    // 如果图像数据缓冲区为空，则返回 false
    if (image_buffer_.empty()) {
        return false;
    }

    //  wheel_data->timestamp大于image_timestamp，说明此时要滤波融合了！
    // 小于则返回，不断累计wheel数据！
    const double image_timestamp = image_buffer_.front()->timestamp;
    if (wheel_data->timestamp < image_timestamp) {
        return false;
    }

    *mono_image_data = image_buffer_.front();  
    image_buffer_.pop_front();  

    // 除了一开始，图像时间戳是-1，其它都是正的
    const double last_used_wheel_timestamp = (last_image_timestamp_ > 0.) ? 
                                             last_image_timestamp_ : 
                                             wheel_buffer_.front()->timestamp; 

    // 收集图像数据时间戳与上一次使用的图像数据时间戳之间的轮子数据段,
    // 收集轮子数据段
    if (!CollectWheelDataBetweenTimes(wheel_buffer_, last_used_wheel_timestamp, 
                                      image_timestamp, wheel_data_segment)) {
        LOG(ERROR) << "[FeedWheelData]: Failed to collect Wheel data between times!";  // 记录错误日志
        return false;
    }

    last_image_timestamp_ = image_timestamp;  // 更新上一次使用的图像数据的时间戳为当前图像数据的时间戳

    return true;
}


/**
 * @brief  向图像数据队列中添加数据
 *
 * @param [in] image_data   图像数据指针
 */
void Synchronizer::FeedMonoImageData(const MonoImageDataConstPtr& image_data) {
    assert(image_data != nullptr); 
    
    // 拒绝回滚的图像数据
    if (!image_buffer_.empty() && image_data->timestamp <= image_buffer_.back()->timestamp) {
        LOG(ERROR) << "[FeedMonoImageData]: Image timestamp rolling back!";  
        return;
    }

    image_buffer_.push_back(image_data);  

    // 如果图像数据缓冲区长度超过设定的最大值，或者图像数据的时间戳早于轮子数据的时间戳，则裁剪缓冲区
    while (image_buffer_.size() > max_image_buffer_length_ || 
           (!wheel_buffer_.empty() && !image_buffer_.empty() && image_buffer_.front()->timestamp < wheel_buffer_.front()->timestamp)) {
        image_buffer_.pop_front();
    }   // 7146363 6940722
}


/**
 * @brief  向imu队列中添加数据
 *
 * @param [in] imu_data   imu数据指针
 */
void Synchronizer::FeedImuData(const ImuDataConstPtr &imu_data) {
    assert(imu_data != nullptr);  
    
    if (!imu_buffer_.empty() && imu_data->timestamp <= imu_buffer_.back()->timestamp) {
        LOG(ERROR) << "[FeedMonoImageData]: Image timestamp rolling back!";  // 记录错误日志
        return;
    }

    imu_buffer_.push_back(imu_data);  

    // 如果imu数据缓冲区长度超过设定的最大值
    while (imu_buffer_.size() > max_imu_buffer_length_ ) {
        imu_buffer_.pop_front();
    }  
}


/**
 * @brief  用于线性插值图像帧附件轮速数据。只是插值两帧图像帧附近两次轮速数据，其余不变
 *
 * @param [in] prev_wheel   轮速数据
 * @param [in] next_wheel   轮速数据
 * @param [in] inter_timestamp     要插值的时间戳
 * @param [in  out] inter_wheel    插值结果
 *
 * @return bool
 */
inline bool Synchronizer::InterpolateWheelData(const WheelData& prev_wheel, 
                                 const WheelData& next_wheel,
                                 const double inter_timestamp, 
                                 WheelData* inter_wheel) {    
    assert(inter_wheel != nullptr);

    const double time_interval = next_wheel.timestamp - prev_wheel.timestamp;
    if (time_interval < 1e-6) {
        LOG(ERROR) << "[InterpolateWheelData]: Time interval between two wheel data is too small!";
        return false;
    }

    if (inter_timestamp < prev_wheel.timestamp || inter_timestamp > next_wheel.timestamp) {
        LOG(ERROR) << "[InterpolateWheelData]: The interpolate timestamp is not in the interval of the two Wheel data.";
        return false;
    }
    
    // 这里的插值就是离哪边近。那边权重就大,eg ratio=0.1,离pre近,so 0.1*next + 0.9*pre
    // 和ORB3里面插值方法不同
    const double ratio = (inter_timestamp - prev_wheel.timestamp) / time_interval;
    const double one_minus_ratio = 1. - ratio;
    inter_wheel->timestamp = inter_timestamp;
    inter_wheel->left = ratio * next_wheel.left + one_minus_ratio * prev_wheel.left;
    inter_wheel->right = ratio * next_wheel.right + one_minus_ratio * prev_wheel.right;

    return true;
}
    


/**
 * @brief  用于收集两帧图像之间的轮速数据。只是插值两帧图像帧附近两次轮速数据，其余不变
 *
 * @param [in] wheel_buffer 存放轮速数据的队列
 * @param [in] start_time   上一帧的图像时间戳（最初无图像设置为第一个轮速数据时间）
 * @param [in] end_time     当前帧的图像时间戳
 * @param [in  out] wheels  存放两image帧 区间内的轮速计数据，至于imu，在进行递推的过程中，每一次都找到最近的时间戳数据即可！
 *
 * @return bool
 */
inline bool Synchronizer::CollectWheelDataBetweenTimes(const std::deque<WheelDataConstPtr>& wheel_buffer, 
                                       const double start_time, const double end_time, 
                                       std::vector<WheelDataConstPtr>* wheels) {
    assert(wheels != nullptr);

    if (wheel_buffer.empty()) {
        LOG(ERROR) << "[CollectWheelDataBetweenTimes]: Wheel buffer is empty!";
        return false;
    }

    if (start_time < wheel_buffer.front()->timestamp || end_time > wheel_buffer.back()->timestamp) {
        LOG(ERROR) << "[CollectWheelDataBetweenTimes]: Search timestamp is out of the Wheel buffer!";
        return false;
    }

    // Check timestamp.
    const double time_interval = end_time - start_time;

    // TODO: make it to be configs.  避免区间无有效数据！比如一开始只有一帧image和wheel
    constexpr double kMinWheelTimeInterval = 0.0001;
    if (time_interval < kMinWheelTimeInterval) {
        LOG(ERROR) << "[CollectWheelDataBetweenTimes]: The interval between start and end time is too small!";
        return false;
    }

    // 找到两帧图像之间的wheel数据
    // Get end_idx. 
    int end_idx = wheel_buffer.size() - 1;
    while (wheel_buffer[end_idx]->timestamp >= end_time) {
        --end_idx;
    }

    // Get start idx.
    int start_idx = end_idx;
    while (wheel_buffer[start_idx]->timestamp > start_time) {
        --start_idx;
    }

    // Interpolate the first data.
    WheelData start_wheel;
    if (!InterpolateWheelData(*(wheel_buffer[start_idx]), *(wheel_buffer[start_idx + 1]), start_time, &start_wheel)) {
        LOG(ERROR) << "[CollectWheelDataBetweenTimes]: Failed to interpolate the start Wheel data!";
        return false;
    }
    wheels->push_back(std::make_shared<WheelData>(start_wheel));

    
    for (size_t i = start_idx + 1; i <= end_idx; ++i) {
        wheels->push_back(wheel_buffer[i]);
    }


    WheelData end_wheel;
    if (!InterpolateWheelData(*(wheel_buffer[end_idx]), *(wheel_buffer[end_idx + 1]), end_time, &end_wheel)) {
        LOG(ERROR) << "[CollectWheelDataBetweenTimes]: Failed to interplate the end Wheel data!";
    }
    wheels->push_back(std::make_shared<WheelData>(end_wheel));

    return true;
}

/**
 * @brief  找到轮速计最接近的imu数据的z轴角速度
 *
 * @param [in] imu_buffer_  存放imu数据的队列
 * @param [in] targetTimestamp   wheel时间戳
 *
 * @return double
 */
double Synchronizer::findClosestIMUData(const std::deque<ImuDataConstPtr> &imu_buffer_, double targetTimestamp){
    double minDiff = std::numeric_limits<double>::max(); // 初始化最小差值为最大值
    double wz = 0;
    int index = 0, i = 0;
    for (const auto& imuData : imu_buffer_) {
        i++;
        double diff = std::abs(imuData->timestamp - targetTimestamp);
        if (diff < minDiff) {
            index = i;
            minDiff = diff;
            wz = imuData->w_z;
        }
    }
    return wz;
}



}  // namespace DataSynchronizer
}  // namespace WPJ
