#pragma once

#include <atomic>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include <Eigen/Core>
#include <opencv2/opencv.hpp>

namespace WPJ {

class Visualizer {
public:
    struct Config {
        double cam_size = 1.5;
        double cam_line_width = 3.;
        double point_size = 2.;
        double wheel_frame_size = 2.;
        double view_point_x = 0.;
        double view_point_y = 0.;
        double view_point_z = 200.;
        double view_point_f = 500.;

        double img_height = 140;
        double img_width = 320;

        int max_traj_length = 100000;
        int max_num_features = 5000;
        
        int max_gps_length = 10000;
        double gps_point_size = 5.;

        bool show_raw_odom = true;
        bool show_gps_points = true;
    };

    Visualizer(const Config& config);
    ~Visualizer() {
        running_flag_ = false;
        viz_thread_->join();
    }

    // 下面的函数貌似都调用了，是为了存放各种状态量值
    // 相机姿态------貌似没有用到
    void DrawCameras(const std::vector<std::pair<Eigen::Matrix3d, Eigen::Vector3d>>& camera_poses);

    // 轮速姿态----貌似没有用到
    void DrawWheelPose(const Eigen::Matrix3d& R_G_O, const Eigen::Vector3d& P_G_O);

    // 点云----貌似没有用到
    void DrawFeatures(const std::vector<Eigen::Vector3d>& features);

    //  特征点------貌似没有用到
    void DrawColorImage(const cv::Mat& image);
    void DrawImage(const cv::Mat& image,
                   const std::vector<Eigen::Vector2d>& tracked_fts, 
                   const std::vector<Eigen::Vector2d>& new_fts);

    // gt------貌似没有用到
    void DrawGroundTruth(const Eigen::Matrix3d& R_G_O, const Eigen::Vector3d& P_G_O);

    // 轮速里程计--------貌似没有用到----可以改为 wheel+imu
    void DrawWheelOdom(const Eigen::Matrix3d& R_G_O, const Eigen::Vector3d& P_G_O);

    // gps------貌似没有用到
    void DrawGps(const Eigen::Vector3d& G_p_Gps);

private:
    void Run();

    void DrawOneCamera(const Eigen::Matrix3d& G_R_C, const Eigen::Vector3d& G_p_C);
    void DrawCameras();         // 调用DrawOneCamera

    void DrawTraj(const std::deque<std::pair<Eigen::Matrix3d, Eigen::Vector3d>>& traj_data);
    void DrawFeatures();
    void DrawWheeFrame(const Eigen::Matrix3d& G_R_O, const Eigen::Vector3d& G_p_O);
    void DrawWheeFrame();
    void DrawGpsPoints();

    const Config config_;
    
    // Thread.
    std::shared_ptr<std::thread> viz_thread_;
    std::atomic<bool> running_flag_;

    // Data buffer.
    std::mutex data_buffer_mutex_;
    std::vector<std::pair<Eigen::Matrix3d, Eigen::Vector3d>> camera_poses_;     // 

    std::deque<std::pair<Eigen::Matrix3d, Eigen::Vector3d>> wheel_traj_;        // 轮速融合视觉后
    std::deque<std::pair<Eigen::Matrix3d, Eigen::Vector3d>> gt_wheel_traj_;
    std::deque<std::pair<Eigen::Matrix3d, Eigen::Vector3d>> wheel_odom_traj_;   // 仅轮速
    std::deque<Eigen::Vector3d> features_;
    std::deque<Eigen::Vector3d> gps_points_;        // 存放可视化的所有gps坐标

    cv::Mat image_;
};

}  // namespace WPJ