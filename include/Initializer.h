#pragma once

#include <State.h>

namespace WPJ {

class Initializer {
public:
    // 构造函数初始化外参和内参
    Initializer(const Eigen::Matrix3d& R_O_C, const Eigen::Vector3d& P_O_C, 
                const double kl, const double kr, const double b);

    // 初始化时间戳和初始状态
    void Initialize(const double timestamp, StateVectorVW* init_state);

private:
    Eigen::Matrix3d R_O_C_;
    Eigen::Vector3d P_O_C_;

    double kl_;
    double kr_;
    double b_;
};

}  // namespace WPJ