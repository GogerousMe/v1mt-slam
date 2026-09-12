#pragma once

#include <deque>
#include <memory>
#include <unordered_map>
#include <Eigen/Geometry>
#include <glog/logging.h>
#include <cmath>

constexpr double kDeg2Rad = M_PI / 180.;
constexpr double kRad2Deg = 180. / M_PI;

namespace WPJ {
    
/****滑窗内状态变量即当前时刻轮速计（Odometry）位姿+N帧的相机位姿****/


/*定义一个单独状态的结构体
**
1 扩展轮速状态
2 扩展相机状态
3 不扩展imu状态-----------不需要，状态向量里面不维护 R_GI and P_GI，因为只使用z轴角速度
*/
struct State {
    
    long int id = -1;   // Global ID.
    
    int size = 0;       // Error state size.----EKF更新时的δx
    
    // 当前传感器状态在状态向量中的index
    // state vector = 当前Odometry位姿+N帧的相机位姿,每一个状态在整个向量中有一个索引
    int index_in_statevector = 0;    
    
};


inline void UpdateSE3(const Eigen::Matrix<double, 6, 1>& delta_x, Eigen::Matrix3d* R, Eigen::Vector3d* p) {
    // Update Rotation.
    const double delta_angle = delta_x.segment<3>(0).norm();    // <片段大小>(开始索引)
    Eigen::Matrix3d delta_R = Eigen::Matrix3d::Identity();
    if (std::abs(delta_angle) > 1e-12) {
        // 角轴-delta_angle即模长角度， 后面是转轴，要归一化
        delta_R = Eigen::AngleAxisd(delta_angle, delta_x.segment<3>(0).normalized());
    }

    // RGO = RGO*ROO'
    *R = R->eval() * delta_R;

    // Update position.
    *p += delta_x.segment<3>(3);
}


inline void UpdateSE2(const Eigen::Matrix<double, 6, 1>& delta_x, Eigen::Matrix3d* R, 
Eigen::Vector3d* p, double &x_yaw){
    // 1 update rotation
    const double delta_yaw = delta_x[2];
    Eigen::Matrix3d delta_Rz = Eigen::Matrix3d::Identity();
    // if (std::abs(delta_yaw) > 1e-12) {
    //     delta_Rz << cos(delta_yaw), -sin(delta_yaw), 0.0,
    //         sin(delta_yaw), cos(delta_yaw), 0.0,
    //         0.0, 0.0, 1.0;
    // }

    delta_Rz = Eigen::AngleAxisd(delta_x[2], Eigen::Vector3d::UnitZ()).toRotationMatrix();

    // RGO = RGO*ROO'
    *R = R->eval() * delta_Rz;
    // *R = *R * delta_Rz;

    // 另一个转换
    // const Eigen::Matrix3d delta_Rz = Eigen::AngleAxisd(delta_yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    // *R = R->eval() * delta_Rz; 

    // 2. Update Position.   don't update z
    (*p)[0] += delta_x(3);
    (*p)[1] += delta_x(4);

    // 3 累计偏航角更新 x_n += K[2] *r  即 x_n += delta_x[2] ;
    x_yaw += delta_x[2];   
}


// 1. 轮速计姿态T_GO
struct WheelPose : public State {
    WheelPose() { 
        size = 6;       
    }

    Eigen::Matrix3d R_G_O;      // 不能把姿态放到基类，否则只要一个类变化，都变化！
    Eigen::Vector3d P_G_O;

    double x_n;         // 当前时刻累计yaw

    // 姿态更新--R(roll, pitch, yaw)---p(x, y, z)----视觉轮速融合
    void Updatevw(const Eigen::Matrix<double, 6, 1>& delta_x) {
        UpdateSE3(delta_x, &R_G_O, &P_G_O);
    }

    // 姿态更新--p(x, y)--R(yaw)-----imu和轮速融合
    void Updateiw(const Eigen::Matrix<double, 6, 1>& delta_x) {
        UpdateSE2(delta_x, &R_G_O, &P_G_O, x_n);
    }
};

// 2. Camera姿态
struct Frame: public State
{
    Frame(){
        size = 6;
    }

    double timestamp;

    Eigen::Matrix3d R_G_C;      // R_GC
    Eigen::Vector3d P_G_C;      // p_GC-----也就是说，特征管理采用了最简单的xyz形式！

    // Features in this frame. ID to point in image.
    std::unordered_map<long int, Eigen::Vector2d> id_pt_map;

    void Update(const Eigen::Matrix<double, 6, 1>& delta_x) {
        UpdateSE3(delta_x, &R_G_C, &P_G_C);
    }
};
using FramePtr = std::shared_ptr<Frame>;


// 3. IMU测量，不会在V+W中更新
struct IMUPose : public State {
    IMUPose() { 
        size = 6;                  // ax ay az wx wy wz    
    }

    Eigen::Matrix3d R_G_I;      
    Eigen::Vector3d P_G_I;
};


// 4. 轮速计内参
struct WheelIntrinsic : public State {
    WheelIntrinsic() { size = 3; }

    double kl;   // 左右轮速系数 
    double kr;
    double b;   // 左右轮轴距 

    // 如果说，轮速会随速度变大，直径变大，那么内参就需要发生改变！
    void Update(const Eigen::Vector3d& delta_x) {
        kl += delta_x[0];
        kr += delta_x[1];
        b  += delta_x[2];
    }
};


// 5. Camera and Wheel 外参
struct Extrinsic : public State {
    Extrinsic() { size = 6; }

    Eigen::Matrix3d R_O_C;  // R_OC
    Eigen::Vector3d P_O_C;  // p_OC

    void Update(const Eigen::Matrix<double, 6, 1>& delta_x) {
        UpdateSE3(delta_x, &R_O_C, &P_O_C);
    }
};



// StateVector = [T_GO  T_GC1 .... T_GCn]  当前轮速计位姿+N帧的相机位姿
struct StateVectorVW {
    double timestamp;
    
    WheelIntrinsic wheel_intrinsic; // 轮子内参是否随速度优化
    
    Extrinsic extrinsic;    // T_OC   ---外参是否优化？
    
    WheelPose wheel_pose;   // T_GO
    
    std::deque<FramePtr> camera_frames;    // T_GC 用队列存放N帧相机帧姿态



    // Covariance.
    Eigen::MatrixXd covarianceVW;   // 动态大小矩阵不可以直接设置为Identity()
    Eigen::MatrixXd covarianceIW;   // 必须确定大小后再setIdentity()

    // 状态更新----用于EKF更新visual和wheel
    void UpdateVW(const Eigen::VectorXd& delta_x) {
        // Update Wheel_pose.
        wheel_pose.Updatevw(delta_x.segment(wheel_pose.index_in_statevector, wheel_pose.size));

        // Update Camera pose.
        for (FramePtr &cam_fm : camera_frames) {
            cam_fm->Update(delta_x.segment(cam_fm->index_in_statevector, cam_fm->size));
        }
    }

    // 状态更新----EKF更新imu和wheel--- delta_x = (0，0，δθ， δx, δy, 0)
    void UpdateIW(const Eigen::VectorXd& delta_x) {
        // Update Wheel_pose.
        wheel_pose.Updateiw(delta_x);   
    }
};



}  // namespace WPJ