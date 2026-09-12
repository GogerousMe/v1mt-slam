#include <Initializer.h>

namespace WPJ {

Initializer::Initializer(const Eigen::Matrix3d& R_O_C, const Eigen::Vector3d& P_O_C, 
                        const double kl, const double kr, const double b) 
    : R_O_C_(R_O_C), P_O_C_(P_O_C), kl_(kl), kr_(kr), b_(b) { }



void Initializer::Initialize(const double timestamp, StateVectorVW* init_state) {
    init_state->timestamp = timestamp;

    // extrinsic----Toc
    init_state->extrinsic.R_O_C = R_O_C_;
    init_state->extrinsic.P_O_C = P_O_C_;

    // wheel intrinsic.
    init_state->wheel_intrinsic.kl = kl_;
    init_state->wheel_intrinsic.kr = kr_;
    init_state->wheel_intrinsic.b = b_;

    // Set initial wheel pose to ZERO.里程计初始位置即世界系原点
    int index_in_statevector = 0;
    init_state->wheel_pose.x_n = 0;     // 初始化偏航角0°
    init_state->wheel_pose.R_G_O.setIdentity();     // 旋转和世界系保持一致，即单位矩阵
    init_state->wheel_pose.P_G_O.setZero();
    init_state->wheel_pose.index_in_statevector = index_in_statevector;

    // Clear camera frame.
    init_state->camera_frames.clear();      // std::deque<CameraFramePtr>

    // Set initial .
    const int cov_size = init_state->wheel_pose.size;  // 6
    init_state->covarianceIW.resize(cov_size, cov_size);  // 初始化wheel-imu融合的协方差矩阵
    init_state->covarianceIW.setIdentity();
    init_state->covarianceVW.resize(cov_size, cov_size);  // 初始化wheel-visual融合的协方差矩阵
    init_state->covarianceVW.setIdentity();
    init_state->covarianceVW *= 1e-12;        // 初始Odometry姿态的协方差 设置一个非常小的值
}

}  // namespace WPJ