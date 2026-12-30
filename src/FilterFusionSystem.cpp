#include <FilterFusionSystem.h>

#include <algorithm>
#include <assert.h>
#include <cmath>
#include <iomanip>
#include <unordered_set>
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
    config_.imu_yaw_ekf_q = param_.imu_param.yaw_ekf_q;
    config_.enable_dynamic_mask = param_.sys_config.enable_dynamic_mask;
    config_.dynamic_mask_class_value = param_.dynamic_mask.dynamic_class_value;
    config_.dynamic_mask_min_remaining_features =
        param_.dynamic_mask.min_remaining_features;
    config_.dynamic_mask_fail_open = param_.dynamic_mask.fail_open;
    config_.dynamic_mask_track_protect_min_age =
        param_.dynamic_mask.track_protect_min_age;
    config_.dynamic_mask_track_confirm_min_hits =
        param_.dynamic_mask.track_confirm_min_hits;
    config_.dynamic_mask_reference_manifest = param_.dynamic_mask.reference_manifest;
    config_.dynamic_mask_supplement_policy = param_.dynamic_mask.supplement_policy;
    config_.enable_frontend_csv = param_.diagnostics.enable_frontend_csv;
    config_.frontend_csv = param_.diagnostics.frontend_csv;
    config_.feature_grid_cols = param_.diagnostics.feature_grid_cols;
    config_.feature_grid_rows = param_.diagnostics.feature_grid_rows;
    config_.enable_feature_trace_csv = param_.diagnostics.enable_feature_trace_csv;
    config_.feature_trace_csv = param_.diagnostics.feature_trace_csv;
    config_.reference_mask_manifest = param_.diagnostics.reference_mask_manifest;

    if (config_.sliding_window_size_ <= 0) {
        LOG(FATAL) << "[FilterFusionSystem]: sliding_window_size must be positive.";
    }
    if (config_.dynamic_mask_min_remaining_features < 0) {
        LOG(FATAL) << "[DynamicMask] min_remaining_features must be non-negative.";
    }
    if (config_.dynamic_mask_class_value < 0 || config_.dynamic_mask_class_value > 255) {
        LOG(FATAL) << "[DynamicMask] dynamic_class_value must fit uint8.";
    }
    if (config_.dynamic_mask_track_protect_min_age < 0) {
        LOG(FATAL) << "[DynamicMask] track_protect_min_age must be non-negative.";
    }
    if (config_.dynamic_mask_track_confirm_min_hits <= 0) {
        LOG(FATAL) << "[DynamicMask] track_confirm_min_hits must be positive.";
    }
    if (config_.dynamic_mask_supplement_policy != "all" &&
        config_.dynamic_mask_supplement_policy != "history_confirmed") {
        LOG(FATAL) << "[DynamicMask] unsupported supplement_policy: "
                   << config_.dynamic_mask_supplement_policy;
    }
    if (config_.dynamic_mask_supplement_policy == "history_confirmed" &&
        config_.dynamic_mask_reference_manifest.empty()) {
        LOG(FATAL) << "[DynamicMask] history_confirmed requires reference_manifest.";
    }
    if (config_.feature_grid_cols <= 0 || config_.feature_grid_rows <= 0) {
        LOG(FATAL) << "[Diagnostics] feature grid dimensions must be positive.";
    }
    std::cout << "[System] visual_update="
              << (config_.enable_visual_update ? "ON" : "OFF")
              << " plane_update="
              << (config_.enable_plane_update ? "ON" : "OFF")
              << " dynamic_mask="
              << (config_.enable_dynamic_mask ? "ON" : "OFF")
              << " frontend_csv="
              << (config_.enable_frontend_csv ? "ON" : "OFF")
              << " feature_trace_csv="
              << (config_.enable_feature_trace_csv ? "ON" : "OFF")
              << " supplement_policy=" << config_.dynamic_mask_supplement_policy
              << " track_protect_min_age=" << config_.dynamic_mask_track_protect_min_age
              << " track_confirm_min_hits=" << config_.dynamic_mask_track_confirm_min_hits
              << " sliding_window=" << config_.sliding_window_size_ << std::endl;

    if (config_.enable_frontend_csv) {
        frontend_stats_file_.open(config_.frontend_csv);
        if (!frontend_stats_file_.is_open()) {
            LOG(ERROR) << "[Diagnostics] failed to open frontend CSV: "
                       << config_.frontend_csv;
            config_.enable_frontend_csv = false;
        } else {
            frontend_stats_file_ << std::setprecision(17);
            frontend_stats_file_
                << "timestamp,frame_index,mask_status,mask_time_diff_ms,"
                << "mask_dynamic_pixel_ratio,features_before,features_after,"
                << "dynamic_new,dynamic_history,unknown_kept,lost_count,"
                << "map_points,ekf_updated,correction_dx,correction_dy,"
                << "correction_dyaw,occupied_grid_count\n";
            std::cout << "[Diagnostics] frontend_csv=" << config_.frontend_csv
                      << " grid=" << config_.feature_grid_cols << 'x'
                      << config_.feature_grid_rows << std::endl;
        }
    }
    if (config_.enable_feature_trace_csv) {
        feature_trace_file_.open(config_.feature_trace_csv);
        if (!feature_trace_file_.is_open()) {
            LOG(ERROR) << "[Diagnostics] failed to open feature trace CSV: "
                       << config_.feature_trace_csv;
            config_.enable_feature_trace_csv = false;
        } else {
            feature_trace_file_ << std::setprecision(17);
            feature_trace_file_
                << "timestamp,frame_index,feature_id,x,y,is_new,filter_mask_class,"
                << "reference_mask_class,decision,relation\n";
            std::cout << "[Diagnostics] feature_trace_csv="
                      << config_.feature_trace_csv << std::endl;
        }
    }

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

    if (config_.enable_dynamic_mask) {
        DynamicMaskProvider::Config mask_config;
        mask_config.manifest_path = param_.dynamic_mask.manifest;
        mask_config.max_time_diff_s = param_.dynamic_mask.max_time_diff_s;
        mask_config.dynamic_class_value = param_.dynamic_mask.dynamic_class_value;
        dynamic_mask_provider_ = std::make_unique<DynamicMaskProvider>(mask_config);
        if (!dynamic_mask_provider_->IsReady()) {
            if (!config_.dynamic_mask_fail_open) {
                LOG(FATAL) << "[DynamicMask] provider initialization failed.";
            }
            LOG(ERROR) << "[DynamicMask] provider unavailable; continuing without filtering.";
        }
    }
    std::string reference_manifest = config_.dynamic_mask_reference_manifest;
    if (reference_manifest.empty() && config_.enable_feature_trace_csv) {
        reference_manifest = config_.reference_mask_manifest;
    }
    if (!config_.dynamic_mask_reference_manifest.empty() &&
        !config_.reference_mask_manifest.empty() &&
        config_.dynamic_mask_reference_manifest != config_.reference_mask_manifest) {
        LOG(FATAL) << "[DynamicMask] filtering and diagnostics reference manifests differ.";
    }
    if (!reference_manifest.empty()) {
        DynamicMaskProvider::Config reference_config;
        reference_config.manifest_path = reference_manifest;
        reference_config.max_time_diff_s = param_.dynamic_mask.max_time_diff_s;
        reference_config.dynamic_class_value = param_.dynamic_mask.dynamic_class_value;
        reference_mask_provider_ =
            std::make_unique<DynamicMaskProvider>(reference_config);
        if (!reference_mask_provider_->IsReady()) {
            if (config_.dynamic_mask_supplement_policy == "history_confirmed") {
                LOG(FATAL) << "[DynamicMask] required reference Mask unavailable.";
            }
            LOG(ERROR) << "[Diagnostics] reference Mask unavailable; "
                       << "feature trace will use reference_mask_class=-1.";
            reference_mask_provider_.reset();
        }
    }
    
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
    if (frontend_stats_file_.is_open()) { frontend_stats_file_.flush(); }
    if (feature_trace_file_.is_open()) { feature_trace_file_.flush(); }
    std::cout << "[SystemSummary] visual_frames=" << visual_frame_count_
              << " visual_ekf_updates=" << visual_update_count_
              << " mask_matched_frames=" << dynamic_mask_matched_frames_
              << " mask_missing_frames=" << dynamic_mask_missing_frames_
              << " mask_fallback_frames=" << dynamic_mask_fallback_frames_
              << " dynamic_discarded_features=" << dynamic_discarded_features_
              << " dynamic_discarded_new_features=" << dynamic_discarded_new_features_
              << " dynamic_discarded_history_features=" << dynamic_discarded_history_features_
              << " dynamic_unknown_features=" << dynamic_unknown_features_
              << " dynamic_track_protected_features=" << dynamic_track_protected_features_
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
        double Q = config_.imu_yaw_ekf_q;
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

        // Update per-track lifecycle counters and prune lost or RANSAC-dropped tracks.
        std::unordered_set<long int> active_pt_ids(tracked_pt_ids.begin(),
                                                   tracked_pt_ids.end());
        for (auto it = feature_track_age_.begin(); it != feature_track_age_.end(); ) {
            if (active_pt_ids.count(it->first) == 0) {
                feature_dynamic_hits_.erase(it->first);
                it = feature_track_age_.erase(it);
            } else {
                ++it;
            }
        }
        for (const long int pt_id : tracked_pt_ids) {
            if (new_pt_ids.count(pt_id) > 0) {
                feature_track_age_[pt_id] = 1;
                feature_dynamic_hits_[pt_id] = 0;
            } else {
                ++feature_track_age_[pt_id];
            }
        }

        const size_t tracked_before_mask = tracked_pt_ids.size();
        size_t frame_dynamic_features = 0;
        size_t frame_dynamic_new_features = 0;
        size_t frame_dynamic_history_features = 0;
        size_t frame_unknown_features = 0;
        const size_t current_visual_frame = visual_frame_count_ + 1;
        bool mask_matched = false;
        bool mask_fallback = false;
        bool feature_trace_written = false;
        double mask_time_diff_s = 0.;
        double mask_dynamic_pixel_ratio = -1.;
        if (config_.enable_dynamic_mask && dynamic_mask_provider_ != nullptr &&
            dynamic_mask_provider_->IsReady()) {
            cv::Mat class_mask;
            if (dynamic_mask_provider_->LoadMask(img_ptr->timestamp, img_ptr->image.size(),
                                                 &class_mask, &mask_time_diff_s)) {
                mask_matched = true;
                ++dynamic_mask_matched_frames_;
                if (config_.enable_frontend_csv && !class_mask.empty()) {
                    cv::Mat dynamic_pixels;
                    cv::compare(class_mask, cv::Scalar(config_.dynamic_mask_class_value),
                                dynamic_pixels, cv::CMP_EQ);
                    mask_dynamic_pixel_ratio =
                        static_cast<double>(cv::countNonZero(dynamic_pixels)) /
                        static_cast<double>(class_mask.total());
                }
                std::vector<Eigen::Vector2d> static_or_unknown_pts;
                std::vector<long int> static_or_unknown_ids;
                std::vector<long int> dynamic_discard_ids;
                std::vector<int> filter_mask_classes(tracked_pt_ids.size(), -1);
                std::vector<int> reference_mask_classes(tracked_pt_ids.size(), -1);
                std::vector<unsigned char> effective_dynamic(tracked_pt_ids.size(), 0);
                std::vector<unsigned char> track_protected(tracked_pt_ids.size(), 0);
                static_or_unknown_pts.reserve(tracked_pts.size());
                static_or_unknown_ids.reserve(tracked_pt_ids.size());

                const bool history_confirmed_policy =
                    config_.dynamic_mask_supplement_policy == "history_confirmed";
                cv::Mat reference_class_mask;
                bool reference_mask_matched = false;
                if (reference_mask_provider_ != nullptr) {
                    reference_mask_matched = reference_mask_provider_->LoadMask(
                        img_ptr->timestamp, img_ptr->image.size(), &reference_class_mask);
                }
                const bool reference_ready_for_policy =
                    !history_confirmed_policy || reference_mask_matched;

                for (size_t index = 0; index < tracked_pt_ids.size(); ++index) {
                    const int x = static_cast<int>(std::lround(tracked_pts[index].x()));
                    const int y = static_cast<int>(std::lround(tracked_pts[index].y()));
                    int class_value = 0;  // Out-of-image queries are UNKNOWN and kept.
                    if (x >= 0 && x < class_mask.cols && y >= 0 && y < class_mask.rows) {
                        class_value = static_cast<int>(class_mask.at<unsigned char>(y, x));
                    }
                    filter_mask_classes[index] = class_value;
                    if (!reference_class_mask.empty() && x >= 0 &&
                        x < reference_class_mask.cols && y >= 0 &&
                        y < reference_class_mask.rows) {
                        reference_mask_classes[index] = static_cast<int>(
                            reference_class_mask.at<unsigned char>(y, x));
                    }
                    const long int pt_id = tracked_pt_ids[index];
                    const bool is_new = new_pt_ids.count(pt_id) > 0;
                    const bool candidate_dynamic =
                        class_value == config_.dynamic_mask_class_value;
                    bool should_discard = candidate_dynamic;
                    if (candidate_dynamic && history_confirmed_policy) {
                        const int reference_class = reference_mask_classes[index];
                        if (!reference_ready_for_policy) {
                            should_discard = false;
                        } else if (reference_class == config_.dynamic_mask_class_value) {
                            // Preserve all C0 decisions, including newly detected points.
                            should_discard = true;
                        } else if (reference_class == 0) {
                            // C3 supplement: one real KLT observation is required first.
                            should_discard = !is_new;
                        } else {
                            // A supplement must not override C0 STATIC or an invalid class.
                            should_discard = false;
                        }
                    }
                    // Track-level temporal confirmation: protect mature static tracks
                    // from single-frame MT false alarms while retaining dynamic hits
                    // across sparse UNKNOWN frames (STATIC decays hits by 1).
                    if (should_discard) {
                        const int hits = ++feature_dynamic_hits_[pt_id];
                        const int age = feature_track_age_[pt_id];
                        const bool mature_track =
                            config_.dynamic_mask_track_protect_min_age > 0 &&
                            age >= config_.dynamic_mask_track_protect_min_age;
                        const bool require_confirm =
                            mature_track ||
                            (config_.dynamic_mask_track_protect_min_age == 0 &&
                             config_.dynamic_mask_track_confirm_min_hits > 1);
                        if (require_confirm &&
                            hits < config_.dynamic_mask_track_confirm_min_hits) {
                            should_discard = false;
                            track_protected[index] = 1;
                            ++dynamic_track_protected_features_;
                        }
                    } else if (class_value == 1) {
                        auto hit_iter = feature_dynamic_hits_.find(pt_id);
                        if (hit_iter != feature_dynamic_hits_.end() && hit_iter->second > 0) {
                            --(hit_iter->second);
                        }
                    }
                    effective_dynamic[index] = should_discard ? 1 : 0;
                    if (should_discard) {
                        dynamic_discard_ids.push_back(tracked_pt_ids[index]);
                        ++frame_dynamic_features;
                        if (is_new) {
                            ++frame_dynamic_new_features;
                        } else {
                            ++frame_dynamic_history_features;
                        }
                    } else {
                        static_or_unknown_pts.push_back(tracked_pts[index]);
                        static_or_unknown_ids.push_back(tracked_pt_ids[index]);
                        if (class_value == 0 ||
                            (history_confirmed_policy && candidate_dynamic &&
                             reference_mask_classes[index] == 0)) {
                            ++frame_unknown_features;
                        }
                    }
                }

                const bool apply_dynamic_filter =
                    reference_ready_for_policy &&
                    (dynamic_discard_ids.empty() || static_or_unknown_ids.size() >=
                         static_cast<size_t>(config_.dynamic_mask_min_remaining_features) ||
                     !config_.dynamic_mask_fail_open);
                if (config_.enable_feature_trace_csv && feature_trace_file_.is_open()) {
                    for (size_t index = 0; index < tracked_pt_ids.size(); ++index) {
                        const int filter_class = filter_mask_classes[index];
                        const int reference_class = reference_mask_classes[index];
                        const bool candidate_dynamic =
                            filter_class == config_.dynamic_mask_class_value;
                        const bool is_effective_dynamic = effective_dynamic[index] != 0;
                        const bool is_new = new_pt_ids.count(tracked_pt_ids[index]) > 0;
                        const char* decision = "keep_other";
                        const char* relation = "not_dynamic";
                        if (candidate_dynamic) {
                            if (reference_class == config_.dynamic_mask_class_value) {
                                relation = "baseline_dynamic";
                            } else if (reference_class == 0) {
                                relation = "added_from_unknown";
                            } else if (reference_class == 1) {
                                relation = "added_from_static";
                            } else {
                                relation = "reference_unavailable";
                            }
                            if (history_confirmed_policy && !reference_mask_matched) {
                                decision = "keep_reference_missing";
                            } else if (history_confirmed_policy && reference_class == 0 &&
                                       is_new) {
                                decision = "keep_supplement_unconfirmed";
                            } else if (history_confirmed_policy && reference_class == 1) {
                                decision = "keep_supplement_conflict";
                            } else if (is_effective_dynamic) {
                                decision = apply_dynamic_filter
                                    ? "discard_dynamic" : "keep_fallback_dynamic";
                            } else if (track_protected[index] != 0) {
                                decision = "keep_track_unconfirmed";
                            } else {
                                decision = "keep_supplement_invalid";
                            }
                        } else if (filter_class == 0) {
                            decision = "keep_unknown";
                        } else if (filter_class == 1) {
                            decision = "keep_static";
                        }
                        feature_trace_file_
                            << img_ptr->timestamp << ',' << current_visual_frame << ','
                            << tracked_pt_ids[index] << ',' << tracked_pts[index].x() << ','
                            << tracked_pts[index].y() << ',' << (is_new ? 1 : 0) << ','
                            << filter_class << ',' << reference_class << ',' << decision
                            << ',' << relation << '\n';
                    }
                    feature_trace_written = true;
                }

                if (apply_dynamic_filter) {
                    const std::unordered_set<long int> lost_ids(lost_pt_ids.begin(),
                                                                 lost_pt_ids.end());
                    for (const long int id : dynamic_discard_ids) {
                        if (lost_ids.count(id) > 0) {
                            LOG(FATAL) << "[DynamicMask] dynamic ID also appeared in lost_pt_ids: "
                                       << id;
                        }
                    }
                    for (const long int id : dynamic_discard_ids) {
                        new_pt_ids.erase(id);
                        feature_track_age_.erase(id);
                        feature_dynamic_hits_.erase(id);
                    }
                    visual_updater_->DiscardFeaturesWithoutUpdate(dynamic_discard_ids, &state_);
                    tracked_pts.swap(static_or_unknown_pts);
                    tracked_pt_ids.swap(static_or_unknown_ids);
                    dynamic_discarded_features_ += dynamic_discard_ids.size();
                    dynamic_discarded_new_features_ += frame_dynamic_new_features;
                    dynamic_discarded_history_features_ += frame_dynamic_history_features;
                    dynamic_unknown_features_ += frame_unknown_features;
                } else {
                    mask_fallback = true;
                    ++dynamic_mask_fallback_frames_;
                    frame_dynamic_features = 0;
                    frame_dynamic_new_features = 0;
                    frame_dynamic_history_features = 0;
                    frame_unknown_features = 0;
                }
            } else {
                ++dynamic_mask_missing_frames_;
            }
        } else if (config_.enable_dynamic_mask) {
            ++dynamic_mask_missing_frames_;
        }

        if (config_.enable_feature_trace_csv && feature_trace_file_.is_open() &&
            !feature_trace_written) {
            const char* decision = config_.enable_dynamic_mask
                ? "keep_mask_missing" : "keep_mask_disabled";
            for (size_t index = 0; index < tracked_pt_ids.size(); ++index) {
                const bool is_new = new_pt_ids.count(tracked_pt_ids[index]) > 0;
                feature_trace_file_
                    << img_ptr->timestamp << ',' << current_visual_frame << ','
                    << tracked_pt_ids[index] << ',' << tracked_pts[index].x() << ','
                    << tracked_pts[index].y() << ',' << (is_new ? 1 : 0)
                    << ",-1,-1," << decision << ",reference_unavailable\n";
            }
        }

        const bool marg_old_state =
            state_.camera_frames.size() >= static_cast<size_t>(config_.sliding_window_size_);

        // 3. Triangulate eligible tracks and apply the visual EKF correction.
        std::vector<Eigen::Vector2d> tracked_features;
        std::vector<Eigen::Vector2d> new_features;
        std::vector<Eigen::Vector3d> map_points;
        const Eigen::Vector3d position_before_visual = state_.wheel_pose.P_G_O;
        const double yaw_before_visual =
            std::atan2(state_.wheel_pose.R_G_O(1, 0), state_.wheel_pose.R_G_O(0, 0));
        const bool update_applied = visual_updater_->UpdateState(
            img_ptr->image, marg_old_state, tracked_pts, tracked_pt_ids,
            lost_pt_ids, new_pt_ids, &state_, &tracked_features,
            &new_features, &map_points);
        if (update_applied) { ++visual_update_count_; }
        const Eigen::Vector3d visual_position_correction =
            state_.wheel_pose.P_G_O - position_before_visual;
        const double yaw_after_visual =
            std::atan2(state_.wheel_pose.R_G_O(1, 0), state_.wheel_pose.R_G_O(0, 0));
        const double visual_yaw_correction = std::atan2(
            std::sin(yaw_after_visual - yaw_before_visual),
            std::cos(yaw_after_visual - yaw_before_visual));

        // 4. Keep the camera clone window bounded after measurements are consumed.
        if (marg_old_state) { MargOldestState(&state_); }

        if (config_.enable_plane_update && plane_updater_ != nullptr) {
            plane_updater_->UpdateState(&state_);
        }

        ++visual_frame_count_;
        if (config_.enable_frontend_csv && frontend_stats_file_.is_open()) {
            std::vector<unsigned char> occupied(
                static_cast<size_t>(config_.feature_grid_cols * config_.feature_grid_rows), 0);
            for (const Eigen::Vector2d& point : tracked_pts) {
                if (point.x() < 0. || point.x() >= img_ptr->image.cols ||
                    point.y() < 0. || point.y() >= img_ptr->image.rows) {
                    continue;
                }
                int grid_x = static_cast<int>(point.x() * config_.feature_grid_cols /
                                              img_ptr->image.cols);
                int grid_y = static_cast<int>(point.y() * config_.feature_grid_rows /
                                              img_ptr->image.rows);
                occupied[static_cast<size_t>(grid_y * config_.feature_grid_cols + grid_x)] = 1;
            }
            size_t occupied_grid_count = 0;
            for (const unsigned char value : occupied) {
                occupied_grid_count += value != 0 ? 1 : 0;
            }
            const char* mask_status = !config_.enable_dynamic_mask
                ? "disabled"
                : (!mask_matched ? "missing" : (mask_fallback ? "fallback" : "matched"));
            frontend_stats_file_
                << img_ptr->timestamp << ',' << visual_frame_count_ << ',' << mask_status << ','
                << (mask_matched ? mask_time_diff_s * 1000. : -1.) << ','
                << mask_dynamic_pixel_ratio << ',' << tracked_before_mask << ','
                << tracked_pt_ids.size() << ',' << frame_dynamic_new_features << ','
                << frame_dynamic_history_features << ',' << frame_unknown_features << ','
                << lost_pt_ids.size() << ',' << map_points.size() << ','
                << (update_applied ? 1 : 0) << ',' << visual_position_correction.x() << ','
                << visual_position_correction.y() << ',' << visual_yaw_correction << ','
                << occupied_grid_count << '\n';
            if (visual_frame_count_ % 100 == 0) { frontend_stats_file_.flush(); }
        }
        if (config_.enable_feature_trace_csv && feature_trace_file_.is_open() &&
            visual_frame_count_ % 100 == 0) {
            feature_trace_file_.flush();
        }
        if (visual_frame_count_ == 1 || visual_frame_count_ % 100 == 0) {
            std::cout << "[Visual] frame=" << visual_frame_count_
                      << " tracked_before_mask=" << tracked_before_mask
                      << " tracked=" << tracked_pt_ids.size()
                      << " new=" << new_pt_ids.size()
                      << " lost=" << lost_pt_ids.size()
                      << " mask="
                      << (config_.enable_dynamic_mask
                              ? (mask_matched ? (mask_fallback ? "fallback" : "matched") : "missing")
                              : "disabled")
                      << " mask_dt_ms=" << (mask_matched ? mask_time_diff_s * 1000. : -1.)
                      << " dynamic_discard=" << frame_dynamic_features
                      << " dynamic_new=" << frame_dynamic_new_features
                      << " dynamic_history=" << frame_dynamic_history_features
                      << " unknown_keep=" << frame_unknown_features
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
