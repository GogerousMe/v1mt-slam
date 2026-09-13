#include <Triangulator.h>
#include <vector>
#include <ceres/ceres.h>
#include <Eigen/Dense>
#include <glog/logging.h>

namespace WPJ {


Triangulator::Triangulator(const Config& config, const Camera::CameraPtr camera) : config_(config), camera_(camera) { } 



/**
 * @brief  三角化
 *
 * @param [in] R_G_Cs  Rwc
 * @param [in out] p_G_Cs  pwc
 * @param [in] im_pts   像素坐标集合
 * @param [in] p_G  三角化结果
 *
 * @return bool
 */
bool Triangulator::Triangulate(const std::vector<Eigen::Matrix3d>& R_G_Cs, 
                               const std::vector<Eigen::Vector3d>& p_G_Cs,
                               const std::vector<Eigen::Vector2d>& im_pts,
                               Eigen::Vector3d* p_G) {
    // 1 Convert camera pose.
    std::vector<Eigen::Matrix3d> C_R_Gs;        // R_cw
    std::vector<Eigen::Vector3d> C_p_Gs;        // p_cw
    C_R_Gs.reserve(R_G_Cs.size());
    C_p_Gs.reserve(p_G_Cs.size());
    for (size_t i = 0; i < R_G_Cs.size(); ++i) {
        const Eigen::Matrix3d& G_R_C = R_G_Cs[i];           // Rwc
        const Eigen::Vector3d& G_p_C = p_G_Cs[i];           // pcw

        const Eigen::Matrix3d C_R_G = G_R_C.transpose();    // Rcw = Rwc^T
        const Eigen::Vector3d C_p_G = -C_R_G * G_p_C;       // pcw = - Rcw * pwc

        C_R_Gs.push_back(C_R_G);
        C_p_Gs.push_back(C_p_G);
    }

    // 2 Project image points to NSP.     将图像点像素坐标投影到归一化像平面
    std::vector<Eigen::Vector2d> NSP_pts;
    NSP_pts.reserve(im_pts.size());
    for (size_t i = 0; i < im_pts.size(); ++i) {
        const Eigen::Vector2d& im_pt = im_pts[i];
        const Eigen::Vector3d NSP_pt = camera_->ImageToCamera(im_pt, 1.);   
        NSP_pts.push_back(NSP_pt.head<2>());
    }

    // 3 Linear triangulation. 利用线性直接线性变换（DLT）方法进行三角测量，初步估计世界坐标系中的三维点（G_p）
    if (!TriangulateDLT(C_R_Gs, C_p_Gs, NSP_pts, p_G)) {
        LOG(WARNING) << "[Triangulate]: Failed to triangulate point using the DLT method.";
        return false;
    }

    if (!p_G->allFinite()) { return false; }
    for (size_t i = 0; i < C_R_Gs.size(); ++i) {
        const Eigen::Vector3d C_p = C_R_Gs[i] * *p_G + C_p_Gs[i];
        if (!C_p.allFinite() || C_p[2] <= config_.min_dist ||
            C_p[2] > config_.max_dist) {
            return false;
        }
    }

    // 4 Non-linear refinement.
    if (!RefineGlobalPoint(camera_, C_R_Gs, C_p_Gs, im_pts, p_G)) {
        return false;
    }

    // 5 Reject if the projection error is too large.对每个相机，检查优化后的三维点投影到图像平面上的误差。
    // 如果任何一个相机的投影误差过大，或者三维点的深度不在合理范围内
    for (size_t i = 0; i < C_R_Gs.size(); ++i) {
        const Eigen::Matrix3d& C_R_G = C_R_Gs[i];
        const Eigen::Vector3d& C_p_G = C_p_Gs[i];
        const Eigen::Vector3d C_p = C_R_G * *p_G + C_p_G;
        // 小于0.1 或者 大于50都不合理！参数设置在配置文件！
        if (C_p[2] < config_.min_dist || C_p[2] > config_.max_dist) {
            return false;
        }

        Eigen::Vector2d exp_I_p;
        if (!camera_->CameraToImage(C_p, &exp_I_p)) {
            LOG(WARNING) << "[Triangulate]: Failed to project refined triangulated point to image.";
            return false;
        }

        const double error = (im_pts[i] - exp_I_p).norm();
        if (error > config_.max_proj_res) {     // 最大像素坐标投影误差设置为5
            LOG(WARNING) << "[Triangulate]: Too large projection error: " << std::fixed << error;
            return false;
        }
    }

    return true;
}

bool Triangulator::TriangulateDLT(const std::vector<Eigen::Matrix3d>& C_R_Gs, 
                    const std::vector<Eigen::Vector3d>& C_p_Gs,
                    const std::vector<Eigen::Vector2d>& NSP_points,
                    Eigen::Vector3d* p_G) {
    const size_t n_obs = C_R_Gs.size();
    Eigen::MatrixXd A(2 * n_obs, 4);
    Eigen::Matrix<double, 1, 4> P1, P2, P3;
    size_t idx = 0;
    for (size_t i = 0; i < n_obs; ++i) {
        const auto& pt = NSP_points[i];
        const double x = pt[0];
        const double y = pt[1];

        const auto&  R = C_R_Gs[i];
        const auto&  p = C_p_Gs[i];
        P1 << R.block<1, 3>(0, 0), p(0);
        P2 << R.block<1, 3>(1, 0), p(1);
        P3 << R.block<1, 3>(2, 0), p(2);
        
        A.block<1, 4>(idx, 0) = x * P3 - P1;
        ++idx;
        A.block<1, 4>(idx, 0) = y * P3 - P2;
        ++idx;
    }

    // Solve Ax = 0.
    const Eigen::Matrix4d H = A.transpose() * A;
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix4d> eigen_solver(H);
    if (eigen_solver.info() != Eigen::Success) {
        LOG(WARNING) << "[TriangulateDLT]: Failed to compute eigenvector of H.";
        return false;
    }
    const Eigen::Vector4d X = eigen_solver.eigenvectors().leftCols<1>();

    if (std::abs(X[3]) < 1e-12) {
        LOG(WARNING) << "[TriangulateDLT]: X[3] is too small!";
        return false;
    }
    *p_G = X.topRows<3>() / X[3];

    return true;                     
}


class ProjectionCostFunc : public ceres::SizedCostFunction<2, 3> {
public:
    ProjectionCostFunc(const Camera::CameraPtr camera,
                       const Eigen::Matrix3d& C_R_G, 
                       const Eigen::Vector3d& C_p_G, 
                       const Eigen::Vector2d& im_pt)
        : camera_(camera), C_R_G_(C_R_G), C_p_G_(C_p_G), im_pt_(im_pt) { }

  virtual ~ProjectionCostFunc() { }

  virtual bool Evaluate(double const* const* parameters,
                        double* residuals,
                        double** jacobians) const {
    const bool compute_jacobian = (jacobians != nullptr && jacobians[0] != nullptr);
    
    const Eigen::Map<const Eigen::Vector3d> p_G(parameters[0]);
    const Eigen::Vector3d C_p = C_R_G_ * p_G + C_p_G_;
    Eigen::Vector2d exp_im_pt;
    Eigen::Matrix<double, 2, 3> J_Ip_wrt_Cp;
    // During nonlinear optimization a trial step may temporarily project
    // outside the image. That is still a valid residual evaluation; strict
    // image-bound and cheirality checks are applied after refinement.
    if (!camera_->CameraToImage(C_p, &exp_im_pt,
                                compute_jacobian ? &J_Ip_wrt_Cp : nullptr,
                                false)) {
        return false;
    }

    // Compute residual.
    Eigen::Map<Eigen::Vector2d> res_vec(residuals);
    res_vec = im_pt_ - exp_im_pt;

    // Compute the Jacobian if asked for.
    if (compute_jacobian) {
        // The jacobian pointer is defined in row-major.
        Eigen::Map<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>> J_wrt_G_p(jacobians[0]);

        const Eigen::Matrix3d& J_Cp_wrt_Gp = C_R_G_;
        // Add negative for the optimization problem.
        J_wrt_G_p = -J_Ip_wrt_Cp * J_Cp_wrt_Gp;
    }

    return true;
  }

private:
    const Camera::CameraPtr camera_;
    const Eigen::Matrix3d C_R_G_;
    const Eigen::Vector3d C_p_G_;
    const Eigen::Vector2d im_pt_;
};


bool Triangulator::RefineGlobalPoint(const Camera::CameraPtr camera,
                       const std::vector<Eigen::Matrix3d>& C_R_Gs, 
                       const std::vector<Eigen::Vector3d>& C_p_Gs,
                       const std::vector<Eigen::Vector2d>& im_points,
                       Eigen::Vector3d* p_G) {
    // Build the problem.
    ceres::Problem problem;
    
    // Add cost functions.
    for (size_t i = 0; i < C_R_Gs.size(); ++i) {
        ceres::CostFunction* cost_func = new ProjectionCostFunc(camera, C_R_Gs[i], C_p_Gs[i], im_points[i]);
        problem.AddResidualBlock(cost_func, new ceres::HuberLoss(std::sqrt(5.99)), p_G->data());
    }

    // Run the solver!
    ceres::Solver::Options options;
    options.linear_solver_type = ceres::DENSE_NORMAL_CHOLESKY;
    options.trust_region_strategy_type = ceres::LEVENBERG_MARQUARDT;
    options.max_num_iterations = 10;
    options.minimizer_progress_to_stdout = false;
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary); 

    if (!summary.IsSolutionUsable() || !p_G->allFinite()) { return false; }

    return true;        
}


}  // namespace WPJ
