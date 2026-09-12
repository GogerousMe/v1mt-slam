#pragma once

#include <iostream>
#include <Eigen/Dense>
#include <cmath>

#include <State.h>

namespace WPJ{



class EFK_Predict{
public:
    EFK_Predict(const double kl, const double kr, const double b, 
                    const double noise_factor = 0.02, 
                    const double roll_pitch_noise = 1e-6, 
                    const double z_noise = 0.0001);

    ~EFK_Predict(){
        std::cout << "预测结束" << std::endl;
    }
    void predict(StateVectorVW* stateW, const Eigen::Vector2d &u_now);

    Eigen::Vector2d wheelpropagator(const double begin_wl, const double begin_wr,
                        const double end_wl, const double end_wr);

    Eigen::Matrix3d Skew(const Eigen::Vector3d& v);


public:
    /******************轮速和imu******************* */
    // 状态协方差矩阵
    Eigen::Matrix<double, 6, 6> P_pre = Eigen::Matrix<double, 6, 6>::Identity();
    Eigen::Matrix<double, 6, 6> P_now = Eigen::Matrix<double, 6, 6>::Identity();

    // 状态雅可比矩阵
    Eigen::Matrix<double, 6, 6> F = Eigen::Matrix<double, 6, 6>::Identity();

    // state Gaussian Noise
    Eigen::Matrix<double, 6, 6> R = Eigen::Matrix<double, 6, 6>::Identity() * 10;

    /******************视觉轮速************** */
    // Intrinsic.
    double kl_;
    double kr_;
    double b_;

    // Noise.
    double noise_factor_;
    double roll_pitch_noise_;
    double z_noise_;
};


    


}