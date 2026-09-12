#pragma once

#include <memory>

#include <Eigen/Core>
#include <opencv2/opencv.hpp>

namespace WPJ {

// 1 利用枚举构建传感器数据类型------- 强类型枚举（C++11及以上）
enum class MeasureType {
    kUnknown,
    kWheel,
    kMonoImage,
    kImu,
    kGNSS
};

struct Measure{
    // 析构函数必须被重写为虚函数！
    // 如果析构函数不是虚函数，那么基类的子类析构函数就不能被调用，资源不能被释放，
    // 就会导致内存泄漏！
    virtual ~Measure() {}  

    double timestamp;
    MeasureType type;

};

struct WheelData : public Measure {
    WheelData() { 
        type = MeasureType::kWheel;
    }
    ~WheelData() override = default;
    
    double left;
    double right;
};
using WheelDataConstPtr = std::shared_ptr<const WheelData>;
using WheelDataPtr = std::shared_ptr<WheelData>;


struct ImuData : public Measure {
    ImuData() { 
        type = MeasureType::kImu;
    }
    ~ImuData() override = default;
    
    double w_z;     // 记录z轴角速度
    // Eigen::Vector3d omega;       // 记录角速度

};
using ImuDataConstPtr = std::shared_ptr<const ImuData>;
using ImuDataPtr = std::shared_ptr<ImuData>;


struct MonoImageData : public Measure {
    MonoImageData() {
        type = MeasureType::kMonoImage;
    }
    virtual ~MonoImageData() override { }

    cv::Mat image;
};
using MonoImageDataConstPtr = std::shared_ptr<const MonoImageData>;
using MonoImageDataPtr = std::shared_ptr<MonoImageData>;



struct GpsData : public Measure {
    GpsData() {
        type = MeasureType::kGNSS;
    }
    ~GpsData() override = default;

    Eigen::Vector3d lon_lat_hei;
    Eigen::Matrix3d cov;
};
using GpsDataConstPtr = std::shared_ptr<const GpsData>;
using GpsDataPtr = std::shared_ptr<GpsData>;

}  // namespace WPJ