#include<EKFPredict.h>


namespace WPJ{

/**
 * @brief  构造函数
 *
 * @param [in] kl    左轮轮速系数
 * @param [in] kr    右轮轮速系数
 * @param [in] b     左右车轮基距  
 * @param [in] noise_factor 视觉轮速融合中关于轮速计噪声矩阵R参数（yaw，x，y）
 * @param [in out] roll_pitch_noise   噪声R参数（roll，pitch）
 * @param [in] z_noise   噪声R参数（z）
 *
 */
EFK_Predict::EFK_Predict(const double kl, const double kr, const double b, 
                    const double noise_factor,  const double roll_pitch_noise, 
                    const double z_noise): kl_(kl), kr_(kr), b_(b), noise_factor_(noise_factor), 
                    roll_pitch_noise_(roll_pitch_noise), z_noise_(z_noise) { 
    // std::cout << "111" << std::endl;
}


/**
 * @brief  状态递推函数
 *
 * @param [in] stateW   状态向量
 * @param [in] u_now    即[delta_p， delta_theta]
 *
 */
void EFK_Predict::predict(StateVectorVW* stateW, const Eigen::Vector2d &u_now)  // input control vector: ( delta_s, delta_theta )
{
    // std::cout<<" start predict "<<std::endl;


    // 1. state prediction---  u_now--(delta_p， delta_theta)
    const Eigen::Matrix3d delta_R = Eigen::AngleAxisd(u_now(1), Eigen::Vector3d::UnitZ()).toRotationMatrix();
    const Eigen::Vector3d delta_p = Eigen::Vector3d(u_now(0), 0., 0.);
    
    const Eigen::Matrix3d old_R_G_O = stateW->wheel_pose.R_G_O;
    const double x_p = stateW->wheel_pose.x_n;

    stateW->wheel_pose.R_G_O = old_R_G_O * delta_R;  
    stateW->wheel_pose.P_G_O += old_R_G_O * delta_p;

    stateW->wheel_pose.x_n += u_now(1);     // yaw

    // std::cout << " old_yaw : " << x_p  << std::endl; 

    // 2. caculate state Jacobian matrix 
    // 2.1 wheel--imu
    F = Eigen::Matrix<double, 6, 6>::Identity();
    F(3, 2) = -u_now(0) * std::sin(x_p);
    F(4, 2) = u_now(0) * std::cos(x_p);

    // 2.2 wheel-image
    Eigen::Matrix<double, 6, 6> J;
    J << delta_R.transpose(),  Eigen::Matrix3d::Zero(), 
                -old_R_G_O *Skew(delta_p), Eigen::Matrix3d::Identity();

    // 3. state covarince prediction
    // 3.1 wheel--imu
    stateW->covarianceIW = F * stateW->covarianceIW * F.transpose() + R;

    // 3.2 wheel-image
    Eigen::Matrix<double, 6, 6> noise = Eigen::Matrix<double, 6, 6>::Zero();    // 分别对应δR和δp的噪声
    noise(0, 0) = roll_pitch_noise_;
    noise(1, 1) = roll_pitch_noise_;
    noise(2, 2) = u_now(1) * u_now(1) * noise_factor_ * noise_factor_;
    noise(3, 3) = u_now(0) * u_now(0) * noise_factor_ * noise_factor_;
    noise(4, 4) = u_now(0) * u_now(0) * noise_factor_ * noise_factor_;
    noise(5, 5) = z_noise_;

    // G'
    Eigen::Matrix<double, 6, 6> J_wrt_delta_pose = Eigen::Matrix<double, 6, 6>::Identity();
    J_wrt_delta_pose.block<3, 3>(3, 3) = old_R_G_O;

    // 预测协方差cov = J*P*J^T + G * n *G^T
    Eigen::Matrix<double, 6, 6> wheel_pose_cov = stateW->covarianceVW.topLeftCorner<6, 6>();
    wheel_pose_cov = J * wheel_pose_cov * J.transpose() + 
        J_wrt_delta_pose * noise * J_wrt_delta_pose.transpose();
    stateW->covarianceVW.topLeftCorner<6, 6>() = wheel_pose_cov;
    
    // Propagate covariance of other states.
    const int cov_size = stateW->covarianceVW.rows();
    const int other_size = cov_size - 6;
    if (other_size <= 0) { return; }

    stateW->covarianceVW.block(0, 6, 6, other_size) = 
        J * stateW->covarianceVW.block(0, 6, 6, other_size).eval();

    //Force symmetric. 通过将其转换为自共轭转置视图来实现的,确保矩阵保持对称
    stateW->covarianceVW = stateW->covarianceVW.eval().selfadjointView<Eigen::Upper>();
}	


Eigen::Vector2d EFK_Predict::wheelpropagator(const double begin_wl, const double begin_wr,
                                    const double end_wl, const double end_wr){
   // Pre-computation.
    const double left_dist = (end_wl - begin_wl) * kl_;         //  VL*dt
    const double right_dist = (end_wr - begin_wr) * kr_;        // VR*dt
    // std::cout << "左轮 - 右轮: " << left_dist -  right_dist << std::endl;
    const double delta_yaw = (right_dist - left_dist) / b_;         // delta_theta    ω = (VR-VL)/2
    const double delta_dist = (right_dist + left_dist) * 0.5;       // delta_p_x      vx = (VR+VL)/2
    
    Eigen::Vector2d x;
    x[0] = delta_dist;
    x[1] = delta_yaw;
    
    return x;
}


inline Eigen::Matrix3d EFK_Predict::Skew(const Eigen::Vector3d& v) {
    Eigen::Matrix3d w;
    w <<  0.,   -v(2),  v(1),
          v(2),  0.,   -v(0),
         -v(1),  v(0),  0.;
    return w;
}

}   // namespace WPJ