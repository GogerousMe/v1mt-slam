#pragma once 
#include <vector>
#include <Camera.h>

namespace WPJ {

class Triangulator {
public:
    struct Config {
        double max_proj_res = 3.;
        double min_dist = 0.1;
        double max_dist = 50.;
    };

    Triangulator(const Config& config, const Camera::CameraPtr camera);

    bool Triangulate(const std::vector<Eigen::Matrix3d>& R_G_Cs, 
                     const std::vector<Eigen::Vector3d>& p_G_Cs,
                     const std::vector<Eigen::Vector2d>& im_pts,
                     Eigen::Vector3d* p_G);
                     
    bool TriangulateDLT(const std::vector<Eigen::Matrix3d>& C_R_Gs, 
                        const std::vector<Eigen::Vector3d>& C_p_Gs,
                        const std::vector<Eigen::Vector2d>& NSP_points,
                        Eigen::Vector3d* G_p);

    bool RefineGlobalPoint(const Camera::CameraPtr camera,
                        const std::vector<Eigen::Matrix3d>& C_R_Gs, 
                        const std::vector<Eigen::Vector3d>& C_p_Gs,
                        const std::vector<Eigen::Vector2d>& im_points,
                        Eigen::Vector3d* G_p);

private:
    Camera::CameraPtr camera_;
    Config config_;
};

}  // namespace WPJ