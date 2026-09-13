#include "Camera.h"

#include <cmath>

namespace WPJ {
namespace Camera {

/**
 * @brief  构造函数，获取针孔相机内参 [fx fy cx cy] and 畸变参数 [k1 k2 p1 p2 p3]
 */
PinholeRadTanCamera::PinholeRadTanCamera(const int width, const int height,
                                         const double fx, const double fy,
                                         const double cx, const double cy,
                                         const double k1, const double k2,
                                         const double p1, const double p2,
                                         const double k3) 
    : Camera(width, height), fx_(fx), fy_(fy), cx_(cx), cy_(cy),
      k1_(k1), k2_(k2), p1_(p1), p2_(p2), k3_(k3) { }



/**
 * @brief  相机坐标系 变换 像素坐标系
 *
 * @param [in] C_p  
 * @param [in out] I_p  
 * @param [in] J_Ip_wrt_Cp 像素残差(u,v)对路标点(x,y,z)的雅可比 2*3
 *
 * @return bool
 */
bool PinholeRadTanCamera::CameraToImage(
    const Eigen::Vector3d& C_p, Eigen::Vector2d* I_p,
    Eigen::Matrix<double, 2, 3>* J_Ip_wrt_Cp,
    const bool check_in_image) const {
    if (!C_p.allFinite() || std::abs(C_p[2]) < 1e-8 ||
        (check_in_image && C_p[2] <= 0.1)) {
        return false;
    }

    if (J_Ip_wrt_Cp) {
        Eigen::Matrix<double, 2, 3> J_norm_wrt_Cp;
        const Eigen::Vector2d N_p = CameraToNormalized(C_p, &J_norm_wrt_Cp);    // 归一化，未去畸变

        Eigen::Matrix2d J_dist_wrt_norm;
        const Eigen::Vector2d D_p = NormalizedToDistortion(N_p, &J_dist_wrt_norm);  // 归一化，去畸变

        Eigen::Matrix2d J_Ip_wrt_dist;
        *I_p = DistortionToImage(D_p, &J_Ip_wrt_dist);

        *J_Ip_wrt_Cp = J_Ip_wrt_dist * J_dist_wrt_norm * J_norm_wrt_Cp;
        
        return !check_in_image || InImage(*I_p);
    }
    
    const Eigen::Vector2d N_p = CameraToNormalized(C_p);
    const Eigen::Vector2d D_p = NormalizedToDistortion(N_p);
    *I_p = DistortionToImage(D_p);

    return !check_in_image || InImage(*I_p);
}


/**
 * @brief  归一化坐标系 变换 像素坐标系
 *
 * @param [in] NSP_p  
 * @param [in out] I_p  
 * @param [in] J_Ip_wrt_NSP
 *
 * @return bool
 */
bool PinholeRadTanCamera::NSPToImage(const Eigen::Vector2d& NSP_p, Eigen::Vector2d* I_p, 
                                     Eigen::Matrix2d* J_Ip_wrt_NSP) const {

    if (J_Ip_wrt_NSP) {
        Eigen::Matrix2d J_dist_wrt_norm;
        const Eigen::Vector2d D_p = NormalizedToDistortion(NSP_p, &J_dist_wrt_norm);

        Eigen::Matrix2d J_Ip_wrt_dist;
        *I_p = DistortionToImage(D_p, &J_Ip_wrt_dist);

        *J_Ip_wrt_NSP = J_Ip_wrt_dist * J_dist_wrt_norm;

        return InImage(*I_p);
    }
    
    const Eigen::Vector2d D_p = NormalizedToDistortion(NSP_p);
    *I_p = DistortionToImage(D_p);

    return InImage(*I_p);
}

/**
 * @brief  像素系转相机系
 *
 * @param [in] I_p  像素坐标
 * @param [in] z   深度
 *
 * @return Eigen::Vector3d 相机系坐标(X, Y, Z)
 */
Eigen::Vector3d PinholeRadTanCamera::ImageToCamera(const Eigen::Vector2d& I_p, const double z) const {
    const Eigen::Vector2d D_p = ImageToDistortion(I_p);
    const Eigen::Vector2d N_p = DistortionToNormalized(D_p);
    return NormalizedToCamera(N_p, z);
}



/**
 * @brief  相机系转归一化系--->本质就是除以深度Z
 *
 * @param [in] C_p  相机系坐标
 * @param [in out] J_norm_wrt_Cp   像素残差(u,v)对路标点(x,y,z)的雅可比 2*3
 *
 * @return Eigen::Vector2d 归一化坐标(X/Z, Y/Z, 1)
 */
Eigen::Vector2d PinholeRadTanCamera::CameraToNormalized(const Eigen::Vector3d& C_p, 
                                                        Eigen::Matrix<double, 2, 3>* J_norm_wrt_Cp) const {
    const double one_over_z = 1. / C_p[2];
    const double x = C_p[0] * one_over_z;
    const double y = C_p[1] * one_over_z;

    if (J_norm_wrt_Cp) {
        const double one_over_z2 = one_over_z * one_over_z;                 // 1/z2
        *J_norm_wrt_Cp << one_over_z, 0.,         -C_p[0] * one_over_z2,
                          0.,         one_over_z, -C_p[1] * one_over_z2;
    }
    return Eigen::Vector2d(x, y);
}


/**
 * @brief  归一化坐标去畸变
 *
 * @param [in] N_p  未去畸变的归一化坐标
 * @param [in out] J_dist_wrt_norm  2*2 去畸变点对畸变点xy的雅可比
 *
 * @return Eigen::Vector2d 去畸变后的归一化坐标
 */
Eigen::Vector2d PinholeRadTanCamera::NormalizedToDistortion(const Eigen::Vector2d& N_p,
                                                            Eigen::Matrix2d* J_dist_wrt_norm) const {
    const double x = N_p[0];
    const double y = N_p[1];

    const double r2 = x * x + y * y;
    const double r4 = r2 * r2;
    const double r6 = r2 * r4;                                                                                                                                                                           
    const double a1 = 2. * x * y;
    const double a2 = r2 + 2. * x * x;
    const double a3 = r2 + 2. * y * y;
    const double radial_factor = 1. + k1_*r2 + k2_*r4 + k3_*r6;

    const double x_dist = radial_factor * x + p1_ * a1 + p2_ * a2;
    const double y_dist = radial_factor * y + p1_ * a3 + p2_ * a1;
    
    // Compute jacobian.
    if (J_dist_wrt_norm) {
        const double J_factor = 2. * k1_ + 4 * k2_ * r2 + 6. * k3_ * r4;
        const double x2 = x * x;
        const double y2 = y * y;
        const double J_xdist_wrt_xnorm = radial_factor + x2 * J_factor + 2. * p1_ * y + 6. * p2_ * x;
        const double J_xdist_wrt_ynorm = x * y * J_factor + 2. * p1_ * x + 2. * p2_ * y;
        const double J_ydist_wrt_xnorm = J_xdist_wrt_ynorm;
        const double J_ydist_wrt_ynorm = radial_factor + y2 * J_factor + 6. * p1_ * y + 2. * p2_ * x;
        *J_dist_wrt_norm << J_xdist_wrt_xnorm, J_xdist_wrt_ynorm,
                            J_ydist_wrt_xnorm, J_ydist_wrt_ynorm;
    }

    return Eigen::Vector2d(x_dist, y_dist);
}

/**
 * @brief  归一化坐标(去畸变)到像素坐标系
 *
 * @param [in] D_p  未去畸变的归一化坐标
 * @param [in out] J_Ip_wrt_dist  像素点uv对归一化坐标D_p的雅可比 2*2
 *
 * @return Eigen::Vector2d 像素坐标(u,v)
 */
Eigen::Vector2d PinholeRadTanCamera::DistortionToImage(const Eigen::Vector2d& D_p,
                                                       Eigen::Matrix2d* J_Ip_wrt_dist) const {
    const double u = D_p[0] * fx_ + cx_;
    const double v = D_p[1] * fy_ + cy_;

    if (J_Ip_wrt_dist) {
        *J_Ip_wrt_dist << fx_, 0,
                          0.,  fy_;
    }

    return Eigen::Vector2d(u, v);
} 


/**
 * @brief  像素坐标系到归一化坐标
 *
 * @param [in] I_p  像素坐标
 *
 * @return Eigen::Vector2d 归一化坐标(x,y)
 */
Eigen::Vector2d PinholeRadTanCamera::ImageToDistortion(const Eigen::Vector2d& I_p) const {
    const double x_dist = (I_p[0] - cx_) / fx_;
    const double y_dist = (I_p[1] - cy_) / fy_;
    return Eigen::Vector2d(x_dist, y_dist);
}




Eigen::Vector2d PinholeRadTanCamera::DistortionToNormalized(const Eigen::Vector2d& D_p) const {
    const int max_niter = 10;
    const double epsilon = 1e-12;

    const double x_dist = D_p[0];
    const double y_dist = D_p[1];
    double x = x_dist;
    double y = y_dist;

    int cnt = 0;
    double error = std::numeric_limits<double>::max();
    while ((cnt++) < max_niter && error > epsilon) {
        // Update x, y.
        const double r2 = x * x + y * y;
        const double icdist = 1. / (1. + ((k3_ * r2 + k2_) * r2 + k1_) * r2);
        const double delta_x = 2. * p1_ * x * y + p2_ * (r2 + 2. * x * x);
        const double delta_y = p1_ * (r2 + 2. * y * y) + 2. * p2_ * x * y;
        x = (x_dist - delta_x) * icdist;
        y = (y_dist - delta_y) * icdist;    

        // Compute error.
        const Eigen::Vector2d D_p_predict = NormalizedToDistortion(Eigen::Vector2d(x, y));
        error = (D_p - D_p_predict).norm();
    }
    
    return Eigen::Vector2d(x, y);
}

/**
 * @brief  归一化坐标到相机系
 *
 * @param [in] N_p  归一化坐标
 * @param [in] z  深度
 *
 * @return Eigen::Vector3d 相机系坐标(x,y,z)
 */
Eigen::Vector3d PinholeRadTanCamera::NormalizedToCamera(const Eigen::Vector2d& N_p, const double z) const {
    const double x = N_p[0] * z;
    const double y = N_p[1] * z;
    return Eigen::Vector3d(x, y, z);
}

}  // namespace Camera
}  // namespace WPJ
