#pragma once
#include <iostream>
#include <Eigen/Core>

#include <State.h>

namespace WPJ {
// 左零空间投影
void LeftNullspaceProjection(const Eigen::MatrixXd& Hx, 
                             const Eigen::MatrixXd& Hf, 
                             const Eigen::VectorXd& res, 
                             Eigen::MatrixXd* H,
                             Eigen::VectorXd* r);
// 降低计算量
void CompressMeasurement(const Eigen::MatrixXd& H, 
                         const Eigen::VectorXd& r, 
                         Eigen::MatrixXd* H_cmp, 
                         Eigen::VectorXd* r_cmp);

// 防止对角线元素为0
void LimitMinDiagValue(const double min_diag_val, Eigen::MatrixXd* mat);


// 卡尔曼更新---ESKF用于视觉轮速融合
void EKFUpdate(const Eigen::MatrixXd& H, 
               const Eigen::VectorXd& r, 
               const Eigen::MatrixXd& Q,
               StateVectorVW* stateVW);


// 卡尔曼更新---EKF用于轮速和imu融合---只利用状态向量中的轮速状态，保证状态量是更新的！
void EKFUpdate(double &r, double &Q,StateVectorVW* stateW);


} // namespace WPJ