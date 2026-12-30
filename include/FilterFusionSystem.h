#pragma once 

#include <iostream>
#include <fstream>
#include <memory>
#include <vector>
#include <string>
#include <unordered_map>

#include <opencv2/opencv.hpp>

#include <DataSynchronizer.h>
#include <Initializer.h>
#include <LoadParam.h>
#include <EKFPredict.h>
#include <EKFUpdate.h>
// #include <State.h>

#include <PlaneUpdater.h>
#include <Visualizer.h>
#include <GpsTransENU.h>

#include <FeatureTracker.h>
#include <Camera.h>
#include <Triangulator.h>
#include <StateAugmentor.h>
#include <StateMarginalizer.h>
#include <VisualUpdater.h>
#include <DynamicMaskProvider.h>

namespace WPJ {

class FilterFusionSystem {
public:
    struct Config {  // 定义系统配置结构体
        int sliding_window_size_ = 10;  // 滑动窗口大小，默认为 10
        bool compute_raw_odom_ =  true;  // 是否计算原始里程计数据，默认为 true

        bool enable_visual_update = false;  // 是否启用相机特征约束和视觉EKF更新
        bool enable_plane_update = true;  // 是否启用平面更新，默认为 true
        bool enable_gps_visual = true;  // 是否可视化GPS，默认为 true
        double imu_yaw_ekf_q = 125.0;
        bool enable_dynamic_mask = false;
        int dynamic_mask_class_value = 2;
        int dynamic_mask_min_remaining_features = 40;
        bool dynamic_mask_fail_open = true;
        int dynamic_mask_track_protect_min_age = 0;
        int dynamic_mask_track_confirm_min_hits = 1;
        std::string dynamic_mask_reference_manifest;
        std::string dynamic_mask_supplement_policy = "all";
        bool enable_frontend_csv = false;
        std::string frontend_csv = "result/frontend_stats.csv";
        int feature_grid_cols = 8;
        int feature_grid_rows = 4;
        bool enable_feature_trace_csv = false;
        std::string feature_trace_csv = "result/feature_trace.csv";
        std::string reference_mask_manifest;
    };

    FilterFusionSystem(const std::string& param_file);  // 构造函数，用于初始化滤波融合系统
    ~FilterFusionSystem();

    // 分别处理 wheel、imu、image、gps
    bool FeedWheelData(const double timestamp, const double left, const double right);

    bool FeedWheelDataOnlyOdom(const double timestamp, const double left, const double right);

    bool FeedIMUData(const double timestamp, const double wz);

    bool FeedImageData(const double timestamp, const cv::Mat& image);

    bool FeedGpsData(const double timestamp, const double longitude, const double latitude, const double height);

    void FeedGroundTruth(const double timestamp, const Eigen::Matrix3d& G_R_O, const Eigen::Vector3d& G_p_O);

private:
    std::vector<std::pair<Eigen::Matrix3d, Eigen::Vector3d>> GetCameraPoses();  // 获取相机位姿

    Config config_;  // 系统配置
    std::unique_ptr<WPJ::Visualizer> viz_;  // 可视化器
    std::unique_ptr<WPJ::GpsVisual> gps_visual_ = nullptr; 
    std::unique_ptr<WPJ::DataSynchronizer::Synchronizer> data_sync_;  // 数据同步器
    std::unique_ptr<WPJ::Initializer> initializer_;      // 滤波器初始化器
    std::unique_ptr<WPJ::EFK_Predict> ekf_predict;  // 轮速传递器


    std::shared_ptr<WPJ::FeatureTracker> feature_tracker_;  // 特征跟踪器对象

    std::shared_ptr<WPJ::Camera::Camera> camera_;  // 相机对象Frame   
     
    std::unique_ptr<VisualUpdater> visual_updater_;  // 更新器
    std::unique_ptr<DynamicMaskProvider> dynamic_mask_provider_ = nullptr;
    // In C3.2 trace runs this provider is read-only. In C3.3 it distinguishes
    // baseline C0 dynamics from candidate-only supplement regions.
    std::unique_ptr<DynamicMaskProvider> reference_mask_provider_ = nullptr;
    std::unique_ptr<PlaneUpdater> plane_updater_ = nullptr;  // 平面更新器，默认为空指针

    bool initialized_;            // 系统是否初始化
    bool isinitGPS = false;       // 是否初始化GPS原点 经纬高        
    Parameter param_;  // 滤波器参数

    StateVectorVW state_;  // 系统状态
    static long int kFrameId;  // 帧 ID
    size_t visual_frame_count_ = 0;
    size_t visual_update_count_ = 0;
    size_t dynamic_mask_matched_frames_ = 0;
    size_t dynamic_mask_missing_frames_ = 0;
    size_t dynamic_mask_fallback_frames_ = 0;
    size_t dynamic_discarded_features_ = 0;
    size_t dynamic_discarded_new_features_ = 0;
    size_t dynamic_discarded_history_features_ = 0;
    size_t dynamic_unknown_features_ = 0;
    size_t dynamic_track_protected_features_ = 0;
    std::unordered_map<long int, int> feature_track_age_;
    std::unordered_map<long int, int> feature_dynamic_hits_;
    std::ofstream frontend_stats_file_;
    std::ofstream feature_trace_file_;

    // Raw wheel Odometry, just for comparison.
    Eigen::Matrix3d odom_G_R_O_;  // 原始里程计的 G_R_O 变换矩阵
    Eigen::Vector3d odom_G_p_O_;  // 原始里程计的 G_p_O 变换向量
    
};

}  // namespace FilterFusion
