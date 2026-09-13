#pragma once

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

    SysConfig sys_config;

    DataSynchronize data_syn;
};

void LoadParam(const std::string& param_file, Parameter* params);

}  // namespace WPJ
