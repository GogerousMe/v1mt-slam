// Batch-only implementation. No drawing thread and no OpenGL dependency.
#include <Visualizer.h>
namespace WPJ {
Visualizer::Visualizer(const Config& c) : config_(c), running_flag_(false) {}
void Visualizer::DrawCameras(const std::vector<std::pair<Eigen::Matrix3d, Eigen::Vector3d>>&) {}
void Visualizer::DrawWheelPose(const Eigen::Matrix3d&,const Eigen::Vector3d&) {}
void Visualizer::DrawFeatures(const std::vector<Eigen::Vector3d>&) {}
void Visualizer::DrawColorImage(const cv::Mat&) {}
void Visualizer::DrawImage(const cv::Mat&,const std::vector<Eigen::Vector2d>&,const std::vector<Eigen::Vector2d>&) {}
void Visualizer::DrawGroundTruth(const Eigen::Matrix3d&,const Eigen::Vector3d&) {}
void Visualizer::DrawWheelOdom(const Eigen::Matrix3d&,const Eigen::Vector3d&) {}
void Visualizer::DrawGps(const Eigen::Vector3d&) {}
}
