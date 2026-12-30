#pragma once

#include <string>

#include <Eigen/Core>

#include <Visualizer.h>
#include <VisualUpdater.h>
#include <PlaneUpdater.h>
#include <Triangulator.h>
#include <FeatureTracker.h>

namespace WPJ {

struct DataSynchronize {
    int max_wheel_buffer_length;   // 1000
    int max_imu_buffer_length;     // 1000
    int max_image_buffer_length;   // 10
    double kMinWheelTimeInterval;
};

struct CamParam {
    double fx;
    double s;
    double fy;
    double cx;
    double cy;
    double k1;
    double k2;
    double p1;
    double p2;
    double k3;

    int width;
    int height;
};

struct WheelParam {
    double kl;
    double kr;
    double b;
    
    double noise_factor;
};

struct IMUParam {
    double noise_factor;
    double yaw_ekf_q = 125.0;
};


struct ExtrinsicParam {
    Eigen::Matrix3d O_R_C;
    Eigen::Vector3d O_p_C;

    Eigen::Vector3d C_p_Gps;
};

struct SysConfig {
    int sliding_window_size;
    bool compute_raw_odom;
    bool enable_visual_update;
    bool enable_plane_update;
    bool enable_gps_visual;
    bool enable_dynamic_mask;
};

struct DynamicMaskParam {
    std::string manifest;
    std::string reference_manifest;
    std::string supplement_policy = "all";
    double max_time_diff_s = 0.01;
    int dynamic_class_value = 2;
    int min_remaining_features = 40;
    bool fail_open = true;
    int track_protect_min_age = 0;
    int track_confirm_min_hits = 1;
};

struct DiagnosticsParam {
    bool enable_frontend_csv = false;
    std::string frontend_csv = "result/frontend_stats.csv";
    int feature_grid_cols = 8;
    int feature_grid_rows = 4;
    bool enable_feature_trace_csv = false;
    std::string feature_trace_csv = "result/feature_trace.csv";
    std::string reference_mask_manifest;
};

struct Parameter {
    // Camera instrinc.
    CamParam cam_intrinsic;
    // Wheel Intrinsic.
    WheelParam wheel_param;
    // IMU Intrinsic.
    IMUParam imu_param;

    // Extrinsic.
    ExtrinsicParam extrinsic;

    Visualizer::Config viz_config;
    Triangulator::Config tri_config;
    KLTFeatureTracker::Config tracker_config;
    VisualUpdater::Config visual_updater_config;
    PlaneUpdater::Config plane_updater_config;
    DynamicMaskParam dynamic_mask;
    DiagnosticsParam diagnostics;

    SysConfig sys_config;

    DataSynchronize data_syn;
};

void LoadParam(const std::string& param_file, Parameter* params);

}  // namespace WPJ
