#include <EKFUpdate.h>

#include <Eigen/Dense>

#include <glog/logging.h>
#include <iomanip>

namespace WPJ {


inline Eigen::Matrix3d Skew(const Eigen::Vector3d& v) {
    Eigen::Matrix3d w;
    w <<  0.,   -v(2),  v(1),
          v(2),  0.,   -v(0),
         -v(1),  v(0),  0.;
    return w;
}


void LeftNullspaceProjection(const Eigen::MatrixXd& Hx, 
                             const Eigen::MatrixXd& Hf, 
                             const Eigen::VectorXd& res, 
                             Eigen::MatrixXd* H,
                             Eigen::VectorXd* r) {
    const size_t rows = Hf.rows();
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(Hf);
    const Eigen::MatrixXd Q = qr.householderQ();
    const Eigen::MatrixXd Q2_trans = Q.rightCols(rows - 3).transpose();
    // QR分解，选择Q2乘以整个残差方程
    *H = Q2_trans * Hx;
    *r = Q2_trans * res;
}

void CompressMeasurement(const Eigen::MatrixXd& H, 
                         const Eigen::VectorXd& r, 
                         Eigen::MatrixXd* H_cmp, 
                         Eigen::VectorXd* r_cmp) {
    // 只有行数大于列数，通过QR分解降低计算复杂度才有意义
    if (H.rows() <= H.cols()) {
        *H_cmp = H;
        *r_cmp = r;
        return;
    }
    // H(m*n) = Q(m*m)*R(m*n)
    Eigen::HouseholderQR<Eigen::MatrixXd> qr(H);
    Eigen::MatrixXd Q = qr.householderQ();  // Q = [Q1(m*n) Q2(m*(m-n))]
    Eigen::MatrixXd Q1_trans = Q.leftCols(H.cols()).transpose();    // Q1
    // R = [R1(n*n) / R2((m-n)*n)]
    *H_cmp = qr.matrixQR().topRows(H.cols()).triangularView<Eigen::Upper>();  // R1
    *r_cmp = Q1_trans * r;
}

void LimitMinDiagValue(const double min_diag_val, Eigen::MatrixXd* mat) {
    for (size_t i = 0; i < mat->rows(); ++i) {
        if ((*mat)(i, i) < min_diag_val) {
            (*mat)(i, i) = min_diag_val;
        }
    }
}

void EKFUpdate(const Eigen::MatrixXd& H, 
               const Eigen::VectorXd& r, 
               const Eigen::MatrixXd& Q,
               StateVectorVW* stateVW) {
    // 标准卡尔曼过程
    const Eigen::MatrixXd P_minus = stateVW->covarianceVW;
    const Eigen::MatrixXd H_trans = H.transpose();
    const Eigen::MatrixXd S = H * P_minus * H_trans + Q;
    const Eigen::MatrixXd S_inv = S.llt().solve(Eigen::MatrixXd::Identity(S.rows(), S.cols()));   
    const Eigen::MatrixXd K = P_minus * H_trans * S_inv;

    // Compute delta_x
    const Eigen::VectorXd delta_x = K * r;

    // Update state
    stateVW->UpdateVW(delta_x);
    
    // Update covariance.
    const Eigen::MatrixXd I_KH = Eigen::MatrixXd::Identity(stateVW->covarianceVW.rows(), stateVW->covarianceVW.rows()) - K * H;
    stateVW->covarianceVW = I_KH * P_minus * I_KH.transpose() + K * Q * K.transpose();

    stateVW->covarianceVW = stateVW->covarianceVW.eval().selfadjointView<Eigen::Upper>();
    LimitMinDiagValue(1e-12, &stateVW->covarianceVW);
}


void EKFUpdate(double &r, double &Q, StateVectorVW* stateW){
    Eigen::Matrix<double, 1, 6>  H;
    H << 0, 0, 1, 0, 0 , 0;
    // 标准卡尔曼过程
    /*
     *****预测：delta_p = (right_dist + left_dist) * 0.5   delta_yaw = (right_dist - left_dist) / b
     *****观测：偏航角δθ = wz * dt ***
     *****残差：r =  wz * dt - (right_dist - left_dist) / b =  wz * dt - (vr - vl) / (b * dt)
     ***** 
    */
    // 1. compute卡尔曼增益K-----可以看出，H用于K和协方差矩阵的计算
    const Eigen::MatrixXd P_now = stateW->covarianceIW;
    const Eigen::Matrix<double, 6, 1> H_trans = H.transpose();
    double S = H * P_now * H_trans + Q;  
    Eigen::MatrixXd K = P_now * H_trans * (1 / S);

    // 2. update state   x = x + k*r
    // 2.1 Compute delta_x
    const Eigen::VectorXd delta_x = K * r;      // K6*1  r1*1

    // // 输出 delta_x
    // std::cout << "delta_x = [";
    // for (int i = 0; i < delta_x.size(); ++i) {
    //     std::cout << delta_x(i);
    //     if (i < delta_x.size() - 1) {
    //         std::cout << ", ";
    //     }
    // }
    // std::cout << "]" << std::endl;
    // 2.2 Update state
    stateW->UpdateIW(delta_x);

    // 3 update cov 常规写法 P =  (I - KH)*P
    stateW->covarianceIW = (Eigen::MatrixXd::Identity(stateW->covarianceIW.rows(), stateW->covarianceIW.rows()) - K * H) * P_now;

    // Update covariance.
    // const Eigen::MatrixXd I_KH = Eigen::MatrixXd::Identity(stateW->covarianceIW.rows(), stateW->covarianceIW.rows()) - K * H;
    // stateW->covarianceIW = I_KH * P_now * I_KH.transpose() + K * Q * K.transpose();

}

}  // namespace WPJ