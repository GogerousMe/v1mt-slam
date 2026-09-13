#include <FilterFusionSystem.h>

#include <assert.h>
#include <cmath>
#include <glog/logging.h>

namespace WPJ {

std::ofstream data_save_file("result/trajectory.txt");  // 相对路径，跑哪个数据集都写这里
 

long int FilterFusionSystem::kFrameId = -1;

FilterFusionSystem::FilterFusionSystem(const std::string& param_file) // 全局坐标系与初始时刻的轮速坐标系重合的坐标系
    : initialized_(false), odom_G_R_O_(Eigen::Matrix3d::Identity()), odom_G_p_O_(Eigen::Vector3d::Zero()) {
    // /// Load parameters.
    WPJ::LoadParam(param_file, &param_);

    config_.compute_raw_odom_ = param_.sys_config.compute_raw_odom;
    config_.sliding_window_size_ = param_.sys_config.sliding_window_size;
    config_.enable_visual_update = param_.sys_config.enable_visual_update;
    config_.enable_plane_update = param_.sys_config.enable_plane_update;
    config_.enable_gps_visual = param_.sys_config.enable_gps_visual;

    if (config_.sliding_window_size_ <= 0) {
        LOG(FATAL) << "[FilterFusionSystem]: sliding_window_size must be positive.";
    }
    std::cout << "[System] visual_update="
              << (config_.enable_visual_update ? "ON" : "OFF")
              << " plane_update="
              << (config_.enable_plane_update ? "ON" : "OFF")
              << " sliding_window=" << config_.sliding_window_size_ << std::endl;

    // param_.data_syn.kMinWheelTimeInterval;
    // 初始化数据同步器
    data_sync_ = std::make_unique<WPJ::DataSynchronizer::Synchronizer>(param_.data_syn.max_wheel_buffer_length,
                            param_.data_syn.max_image_buffer_length,
                            param_.data_syn.max_imu_buffer_length);

    // 外参Roc、Poc、左右轮速系数kl、kr、左右轮轴距b
    initializer_ = std::make_unique<Initializer>(param_.extrinsic.O_R_C, param_.extrinsic.O_p_C, 
        param_.wheel_param.kl, param_.wheel_param.kr, param_.wheel_param.b);

    ekf_predict = std::make_unique<EFK_Predict>(param_.wheel_param.kl, param_.wheel_param.kr, param_.wheel_param.b, 
                                               param_.wheel_param.noise_factor);
    // // 相机内参
    camera_ = std::make_shared<WPJ::Camera::PinholeRadTanCamera>(
        param_.cam_intrinsic.width, param_.cam_intrinsic.height,
        param_.cam_intrinsic.fx, param_.cam_intrinsic.fy,
        param_.cam_intrinsic.cx, param_.cam_intrinsic.cy,
        param_.cam_intrinsic.k1, param_.cam_intrinsic.k2,
        param_.cam_intrinsic.p1, param_.cam_intrinsic.p2,
        param_.cam_intrinsic.k3);

    const auto triangulator = std::make_shared<WPJ::Triangulator>(param_.tri_config, camera_);

    // // Create feature tracker.
    Eigen::Matrix<double, 8, 1> cam_intrin;
    cam_intrin << param_.cam_intrinsic.fx, param_.cam_intrinsic.fy,
                  param_.cam_intrinsic.cx, param_.cam_intrinsic.cy,
                  param_.cam_intrinsic.k1, param_.cam_intrinsic.k2,
                  param_.cam_intrinsic.p1, param_.cam_intrinsic.p2;

    feature_tracker_ = std::make_shared<WPJ::KLTFeatureTracker>(param_.tracker_config); 

    visual_updater_ = std::make_unique<VisualUpdater>(param_.visual_updater_config, camera_, feature_tracker_, triangulator);
    
    if (config_.enable_plane_update) { // 如果启用平面更新，初始化平面更新器
        plane_updater_ = std::make_unique<PlaneUpdater>(param_.plane_updater_config);
    } 

    if (config_.enable_gps_visual) {
        gps_visual_ = std::make_unique<WPJ::GpsVisual>(param_.extrinsic.C_p_Gps);
    }

    viz_ = std::make_unique<WPJ::Visualizer>(param_.viz_config);

    if (!data_save_file.is_open()) {
        std::cout << "Failed to open the data_save_file for writing.";
    }  
}

FilterFusionSystem::~FilterFusionSystem() {
    if (data_save_file.is_open()) { data_save_file.flush(); }
    std::cout << "[SystemSummary] visual_frames=" << visual_frame_count_
              << " visual_ekf_updates=" << visual_update_count_
              << " initialized=" << (initialized_ ? 1 : 0);
    if (initialized_) {
        std::cout << " final_z=" << state_.wheel_pose.P_G_O[2];
    }
    std::cout << std::endl;
}


/****************************融合主流程*************************************/
bool FilterFusionSystem::FeedWheelData(const double timestamp, const double left, const double right) {
    // // Convert to internal struct.
    const WPJ::WheelDataPtr wheel_ptr = std::make_shared<WPJ::WheelData>();
    wheel_ptr->timestamp = timestamp;
    wheel_ptr->left = left;
    wheel_ptr->right = right;

    // Sync with image data.
    std::vector<WPJ::WheelDataConstPtr> wheel_data_segment;
    WPJ::MonoImageDataConstPtr img_ptr;
    if (!data_sync_->FeedWheelData(wheel_ptr, &wheel_data_segment, &img_ptr)) { 
        return true;
    }

    // Initialize.
    if (!initialized_) {
        initializer_->Initialize(img_ptr->timestamp, &state_);
        initialized_ = true;
        return true;
    }

    // Propagate state.
    for (size_t i = 1; i < wheel_data_segment.size(); ++i) {
        const auto begin_wheel = wheel_data_segment[i-1];
        const auto end_wheel = wheel_data_segment[i];

        // Check timestamp.
        assert(std::abs(begin_wheel->timestamp - state_.timestamp) < 1e-6);
        Eigen::Vector2d u = ekf_predict->wheelpropagator(begin_wheel->left, begin_wheel->right,
                     end_wheel->left,  end_wheel->right);
        ekf_predict->predict(&state_, u);

        // predect_delta_theta = u[1]     observe_delta_theta = wz * dt
        double delta_t = end_wheel->timestamp - begin_wheel->timestamp;
        
        double pre_wz = data_sync_->findClosestIMUData(data_sync_->imu_buffer_, begin_wheel->timestamp);
        double cur_wz = data_sync_->findClosestIMUData(data_sync_->imu_buffer_, end_wheel->timestamp);
        double observe_delta_theta = delta_t * ( pre_wz + cur_wz ) * 0.52;

        double err = observe_delta_theta - u[1];
        // double Q = 0.5;   // CQU
        double Q = 125;      // KAIST    130
        EKFUpdate(err, Q, &state_);


        // Set timestamp.
        state_.timestamp = end_wheel->timestamp;
        
    }

    if (config_.enable_visual_update) {
        // 1. Clone the camera pose after wheel/IMU propagation to this image timestamp.
        AugmentState(img_ptr->timestamp, (++kFrameId), &state_);

        const auto image_type = img_ptr->type;
        if (image_type != WPJ::MeasureType::kMonoImage) {
            LOG(ERROR) << "[FeedWheelData]: Unsupported image type for visual update.";
            return false;
        }

        // 2. Track image features. lost_pt_ids are valid visual measurements here;
        // V1-MT dynamic removals will use a separate ID collection in stage D.
        std::vector<Eigen::Vector2d> tracked_pts;
        std::vector<long int> tracked_pt_ids;
        std::vector<long int> lost_pt_ids;
        std::set<long int> new_pt_ids;
        feature_tracker_->TrackImage(img_ptr->image, &tracked_pts, &tracked_pt_ids,
                                     &lost_pt_ids, &new_pt_ids);

        const bool marg_old_state =
            state_.camera_frames.size() >= static_cast<size_t>(config_.sliding_window_size_);

        // 3. Triangulate eligible tracks and apply the visual EKF correction.
        std::vector<Eigen::Vector2d> tracked_features;
        std::vector<Eigen::Vector2d> new_features;
        std::vector<Eigen::Vector3d> map_points;
        const bool update_applied = visual_updater_->UpdateState(
            img_ptr->image, marg_old_state, tracked_pts, tracked_pt_ids,
            lost_pt_ids, new_pt_ids, &state_, &tracked_features,
            &new_features, &map_points);
        if (update_applied) { ++visual_update_count_; }

        // 4. Keep the camera clone window bounded after measurements are consumed.
        if (marg_old_state) { MargOldestState(&state_); }

        if (config_.enable_plane_update && plane_updater_ != nullptr) {
            plane_updater_->UpdateState(&state_);
        }

        ++visual_frame_count_;
        if (visual_frame_count_ == 1 || visual_frame_count_ % 100 == 0) {
            std::cout << "[Visual] frame=" << visual_frame_count_
                      << " tracked=" << tracked_pt_ids.size()
                      << " new=" << new_pt_ids.size()
                      << " lost=" << lost_pt_ids.size()
                      << " map_points=" << map_points.size()
                      << " window=" << state_.camera_frames.size()
                      << " ekf_updates=" << visual_update_count_
                      << " z=" << state_.wheel_pose.P_G_O[2] << std::endl;
        }

        viz_->DrawWheelPose(state_.wheel_pose.R_G_O, state_.wheel_pose.P_G_O);
        viz_->DrawFeatures(map_points);
        viz_->DrawCameras(GetCameraPoses());
        viz_->DrawImage(img_ptr->image, tracked_features, new_features);
    }
    
    const double yaw = std::atan2(state_.wheel_pose.R_G_O(1, 0), state_.wheel_pose.R_G_O(0, 0));
    data_save_file << std::to_string(state_.timestamp) << " "
    << state_.wheel_pose.P_G_O[0] << " "
    << state_.wheel_pose.P_G_O[1] << " "
    << state_.wheel_pose.P_G_O[2] << " "
    << yaw << "\n";  // 第5列 = yaw(rad)，从 R_G_O 提取（x_n 在视觉更新后不会同步）

    if (config_.compute_raw_odom_) {
        viz_->DrawWheelOdom(state_.wheel_pose.R_G_O, state_.wheel_pose.P_G_O);
    }

    return true;
}


/**************************test WI odom*************************************************8*/
// // 记录上一次的轮速时间戳   左轮脉冲  右轮脉冲
// double pre_time = 0, pre_wl = 0, pre_wr = 0;
// bool is_init = false;
// double pre_gz = 0;		// 上一次imu的z轴角速度
// // 状态协方差矩阵


// Eigen::Matrix<double, 1, 6> H = Eigen::Matrix<double, 1, 6>::Zero();
// bool FilterFusionSystem::FeedWheelDataOnlyOdom(const double timestamp, const double left, const double right) {

//     // Initialize.
//     if (!initialized_) {
//         initializer_->Initialize(timestamp, &state_);
//         pre_time = timestamp;
//         pre_wl = left;
//         pre_wr = right;
//         initialized_ = true;
//         pre_gz = data_sync_->findClosestIMUData(data_sync_->imu_buffer_, timestamp);
//         return true;
//     }

//     Eigen::Vector2d u = ekf_predict->wheelpropagator(pre_wl, pre_wr,
//                     left,  right);
//     ekf_predict->predict(&state_, u);


//     // predect_delta_theta = u[1]     observe_delta_theta = wz * dt
//     double delta_t = timestamp - pre_time;
    
//     // double pre_wz = data_sync_->findClosestIMUData(data_sync_->imu_buffer_, pre_time);
//     double cur_wz = data_sync_->findClosestIMUData(data_sync_->imu_buffer_, timestamp);
//     // double observe_delta_theta = delta_t * ( pre_wz + cur_wz ) * 0.5;
//     double observe_delta_theta = delta_t * ( pre_gz + cur_wz ) * 0.52;

//     double err = observe_delta_theta - u[1];
//     // std::cout << "observe_delta_theta : " << observe_delta_theta << std::endl; 
//     double Q = 0.5;

//     /*******************************************************/
//     H << 0, 0, 1, 0, 0 , 0;     // 这里其实是观测矩阵C，因为是线性方程，无需求解雅可比

//     Eigen::Matrix<double, 6, 6> P_now = state_.covarianceIW;
//     // 卡尔曼增益
//     double S = H * P_now * H.transpose() + Q;
//     Eigen::Matrix<double, 6, 1> K = P_now * H.transpose() * (1 / S);

//     // 状态更新
//     // x_now += K * error;
//     const Eigen::Matrix3d delta_R = Eigen::AngleAxisd(K[2] * err, Eigen::Vector3d::UnitZ()).toRotationMatrix();
//     state_.wheel_pose.P_G_O[0] += K[3] * err;
//     state_.wheel_pose.P_G_O[1] += K[4] * err;
//     state_.wheel_pose.x_n += K[2] * err;
//     state_.wheel_pose.R_G_O = state_.wheel_pose.R_G_O * delta_R;       

//     // 状态协方差更新
//     P_now = (Eigen::Matrix<double, 6, 6>::Identity() - K * H) * P_now;
//     state_.covarianceIW = P_now;

//     /***************************************************************/

//     // EKFUpdate(err, Q, &state_);

//     // Set timestamp.
//     state_.timestamp = timestamp;
//     pre_time = timestamp;
//     pre_wl = left;
//     pre_wr = right;    
//     pre_gz = cur_wz;

//     data_save_file << std::to_string(state_.timestamp) << " " 
//     << state_.wheel_pose.P_G_O[0] << " " 
//     << state_.wheel_pose.P_G_O[1] << " " 
//     << state_.wheel_pose.P_G_O[2] << " "
//     << 0 << " "
//     << 0 << " "
//     << 0 << " "
//     << 1 << "\n";
    

//     if (config_.compute_raw_odom_) {
//         viz_->DrawWheelOdom(state_.wheel_pose.R_G_O, state_.wheel_pose.P_G_O);
//     }

//     return true;
// }



/*******************把图像数据添加到缓冲队列queue********************************/ 
bool FilterFusionSystem::FeedImageData(const double timestamp, const cv::Mat& image) {
    // Convert to internal struct.
    const WPJ::MonoImageDataPtr img_ptr = std::make_shared<WPJ::MonoImageData>();
    img_ptr->timestamp = timestamp;
    img_ptr->image = image;

    // Sync with wheel data.
    data_sync_->FeedMonoImageData(img_ptr);
    return true;
}



/*******************把IMU数据添加到缓冲队列queue********************************/ 
bool FilterFusionSystem::FeedIMUData(const double timestamp, const double wz_) {
    // Convert to internal struct.----
    const WPJ::ImuDataPtr imu_ptr = std::make_shared<WPJ::ImuData>();
    imu_ptr->timestamp = timestamp;
    imu_ptr->w_z = wz_;


    // Sync with wheel data.
    data_sync_->FeedImuData(imu_ptr);
    return true;
}

/***********************可视化gps轨迹******************************/


bool FilterFusionSystem::FeedGpsData(const double timestamp, const double longitude, const double latitude, const double height) {

    Eigen::Vector3d gps_llh;
    gps_llh[0] = longitude;
    gps_llh[1] = latitude;
    gps_llh[2] = height;


    if (isinitGPS == false) {
        gps_visual_->SetInitLonLatHei(gps_llh);
        isinitGPS = true;
        return true;
    }

    Eigen::Vector3d init_llh;
    if (gps_visual_->GetInitLonLatHei(&init_llh)) {
        // 经纬度直接转换为坐标
        Eigen::Vector3d G_p_Gps = gps_visual_->ConvertLonLatHeiToENU(init_llh, gps_llh);

        // TODO: Do not use height.
        G_p_Gps[2] = 0.;

        // 旋转矩阵
        Eigen::Matrix3d R;
        R << 0, 1, 0,
            -1,  0, 0,
            0,  0, 1;

        // 计算旋转后的向量---东北天坐标系和车辆坐标系相差一个旋转---这里只是粗糙的转换
        Eigen::Vector3d G_p_Gps_NWU = R * R * G_p_Gps;  // ENU

        viz_->DrawGps(G_p_Gps_NWU);
    }

    return true;
}


/****************************可视化真实地图**********************************/
 void FilterFusionSystem::FeedGroundTruth(const double timestamp, const Eigen::Matrix3d& G_R_O, const Eigen::Vector3d& G_p_O) {
     viz_->DrawGroundTruth(G_R_O, G_p_O);
 }


/*****************************获取相机帧姿态************************************/
std::vector<std::pair<Eigen::Matrix3d, Eigen::Vector3d>> FilterFusionSystem::GetCameraPoses() {
    std::vector<std::pair<Eigen::Matrix3d, Eigen::Vector3d>> cam_poses;
    cam_poses.clear();
    // for (const auto& cam_fm : state_.camera_frames) {
    //     cam_poses.emplace_back(cam_fm->G_R_C, cam_fm->G_p_C);
    // }

    return cam_poses;
}

}  // namespace FilterFusion
