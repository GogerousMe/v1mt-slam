#pragma once

#include <Eigen/Dense>
#include <opencv2/opencv.hpp>

namespace WPJ {

class FeatureTracker {
public:
    FeatureTracker();
    virtual ~FeatureTracker() { }
    // = 0 表示这是一个纯虚函数, 任何继承该基类的派生类都必须重写这个纯虚函数
    virtual void TrackImage(const cv::Mat& image, 
                            std::vector<Eigen::Vector2d>* tracked_pts, 
                            std::vector<long int>* tracked_pt_ids,
                            std::vector<long int>* lost_pt_ids = nullptr,
                            std::set<long int>* new_pt_ids = nullptr) = 0;

    virtual void DeleteFeature(const long int pt_id) = 0;

protected:
    static long int corner_id_;
};



class KLTFeatureTracker : public FeatureTracker {
public:
    struct Config {
        int max_num_corners = 100;
        double quality_level = 0.01;
        double min_dist = 40.;
    };

    KLTFeatureTracker(const Config& config);

    virtual void TrackImage(const cv::Mat& image, 
                    std::vector<Eigen::Vector2d>* tracked_pts, 
                    std::vector<long int>* tracked_pt_ids,
                    std::vector<long int>* lost_pt_ids = nullptr,
                    std::set<long int>* new_pt_ids = nullptr);

    virtual void DeleteFeature(const long int pt_id);
    
private:
    void CreateMask(const int width, const int heigth, const std::vector<Eigen::Vector2d>& points, cv::Mat* mask);
    
    Config config_;
    cv::Mat last_image_;
    std::vector<cv::Point2f> last_cv_pts_;
    std::vector<long int> last_pt_ids_;
};

}  // namespace WPJ