#include <StateAugmentor.h>

namespace WPJ {

inline Eigen::Matrix3d Skew(const Eigen::Vector3d& v) {
    Eigen::Matrix3d w;
    w <<  0.,   -v(2),  v(1),
          v(2),  0.,   -v(0),
         -v(1),  v(0),  0.;
    return w;
}

/// Causion: This function does not process frame id
void AugmentState(const double timestamp, const long int frame_id, StateVectorVW* state) {
    const FramePtr cam_frame = std::make_shared<Frame>();
    cam_frame->timestamp = timestamp;
    cam_frame->id = frame_id;
    
    // Compute mean. R_GC = R_GO * R_OC
    cam_frame->R_G_C = state->wheel_pose.R_G_O * state->extrinsic.R_O_C;
    // P_GC = P_GO + R_GO * P_OC
    cam_frame->P_G_C = state->wheel_pose.P_G_O + state->wheel_pose.R_G_O * state->extrinsic.P_O_C;

    // Set index.   这个id刚好对应于其状态增广时协方差那个维度！
    cam_frame->index_in_statevector = state->covarianceVW.rows();

    // Push to state vector.
    state->camera_frames.push_back(cam_frame);

    // Extend covaraicne. 增广协方差矩阵
    const int old_size = state->covarianceVW.rows();
    const int new_size = old_size + 6;
    state->covarianceVW.conservativeResize(new_size, new_size);       // 调整矩阵的大小，保留矩阵中已有的元素，并将新添加的元素初始化为零
    state->covarianceVW.block(old_size, 0, 6, new_size).setZero();    // 左下
    state->covarianceVW.block(0, old_size, new_size, 6).setZero();    // 右上

    /// Compute covariance.
    // J(6*(6N+6),只不过后面6N都是0，只需要计算前面6*6的雅可比矩阵--因为odometry预测相机姿态，所以和之前N帧相机无关，导数为0S)
    // R_CO , 0 // R_GC* P_OC   I
    Eigen::Matrix<double, 6, 6> J_wrt_wheel_pose;
    J_wrt_wheel_pose << state->extrinsic.R_O_C.transpose(), Eigen::Matrix3d::Zero(),
                        -state->wheel_pose.R_G_O * Skew(state->extrinsic.P_O_C), 
                        Eigen::Matrix3d::Identity();
    // 状态增广后的协方差右下角确实只需这样简单计算---JPJ^T
    const Eigen::Matrix<double, 6, 6> cov11 = state->covarianceVW.block<6, 6>(0, 0);
    state->covarianceVW.block<6, 6>(old_size, old_size) = J_wrt_wheel_pose * cov11 * J_wrt_wheel_pose.transpose();
    
    // 计算JP
    const auto& cov_top_rows = state->covarianceVW.block(0, 0, 6, old_size);
    state->covarianceVW.block(old_size, 0, 6, old_size) = J_wrt_wheel_pose * cov_top_rows;

    // Force symmetric. 保持对称
    state->covarianceVW = state->covarianceVW.eval().selfadjointView<Eigen::Lower>();
}

}  // namespace WPJ