#pragma once

#include <memory>

#include <Eigen/Core>

namespace WPJ {
namespace Camera {

/* 
相机类：管理相机内参和投影函数（相机系--->归一化系--->去畸变--->图像坐标系）    
为了程序可拓展性，写一个相机的基类，然后构建其子类相机模型，如针孔相机模型、鱼眼相机模型   
= 0 表示这是一个纯虚函数, 任何继承该基类的派生类都必须重写这个纯虚函数
*/
class Camera {
public:
    Camera(const int width, const int height) : width_(width), height_(height) { }
    
    virtual bool CameraToImage(
        const Eigen::Vector3d& C_p, Eigen::Vector2d* I_p,
        Eigen::Matrix<double, 2, 3>* J_Ip_wrt_Cp = nullptr,
        bool check_in_image = true) const = 0;

    virtual bool NSPToImage(const Eigen::Vector2d& NSP_p, Eigen::Vector2d* I_p, 
                            Eigen::Matrix2d* J_Ip_wrt_NSP = nullptr) const = 0;
                            
    virtual Eigen::Vector3d ImageToCamera(const Eigen::Vector2d& I_p, const double z = 1.) const = 0;

    // 检查一个像素点是否在图像中
    inline bool InImage(const int u, const int v, const int u_edge = 0, const int v_edge = 0) const {
        if (u < u_edge || v < v_edge || u >= (width_ - u_edge) || v >= (height_ - v_edge)) {
            return false;
        }
        return true;
    }

    inline bool InImage(const Eigen::Vector2d& I_p) const {
        return InImage(I_p[0], I_p[1]);
    }

    inline int width() { return width_; }
    inline int height() { return height_; }
    
protected: 
    int width_;
    int height_;
};


class PinholeRadTanCamera : public Camera {
public:
    PinholeRadTanCamera(const int width, const int height,
                        const double fx, const double fy,
                        const double cx, const double cy,
                        const double k1 = 0., const double k2 = 0.,
                        const double p1 = 0., const double p2 = 0.,
                        const double k3 = 0.);
    
    virtual bool CameraToImage(
        const Eigen::Vector3d& C_p, Eigen::Vector2d* I_p,
        Eigen::Matrix<double, 2, 3>* J_Ip_wrt_Cp = nullptr,
        bool check_in_image = true) const;
    
    virtual bool NSPToImage(const Eigen::Vector2d& NSP_p, Eigen::Vector2d* I_p, 
                            Eigen::Matrix2d* J_Ip_wrt_NSP = nullptr) const;

    virtual Eigen::Vector3d ImageToCamera(const Eigen::Vector2d& I_p, const double z = 1.) const;
    
private:
    // Project 3D points in the camera frame to the 2D image.
    Eigen::Vector2d CameraToNormalized(const Eigen::Vector3d& C_p, 
                                       Eigen::Matrix<double, 2, 3>* J_norm_wrt_Cp = nullptr) const;
    Eigen::Vector2d NormalizedToDistortion(const Eigen::Vector2d& N_p,
                                           Eigen::Matrix2d* J_dist_wrt_norm = nullptr) const;
    Eigen::Vector2d DistortionToImage(const Eigen::Vector2d& D_p,
                                      Eigen::Matrix2d* J_Ip_wrt_dist = nullptr) const;

    // Project the 2D image points to the 3D points in the camera.
    Eigen::Vector2d ImageToDistortion(const Eigen::Vector2d& I_p) const;
    Eigen::Vector2d DistortionToNormalized(const Eigen::Vector2d& D_p) const;
    Eigen::Vector3d NormalizedToCamera(const Eigen::Vector2d& N_p, const double z = 1.) const;

    // The intrinsic.
    double fx_;
    double fy_;
    double cx_;
    double cy_;

    // The distortion parameter
    double k1_;
    double k2_;
    double k3_;
    double p1_;
    double p2_;
};


using CameraPtr = std::shared_ptr<Camera>;

}  // namespace Camera
}  // namespace WPJ
