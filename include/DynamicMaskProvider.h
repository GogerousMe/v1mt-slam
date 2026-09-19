#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

namespace WPJ {

class DynamicMaskProvider {
public:
    struct Config {
        std::string manifest_path;
        double max_time_diff_s = 0.01;
        int dynamic_class_value = 2;
    };

    explicit DynamicMaskProvider(const Config& config);

    bool IsReady() const { return !entries_.empty(); }

    bool LoadMask(double timestamp_s, const cv::Size& image_size,
                  cv::Mat* class_mask, double* time_diff_s = nullptr) const;

private:
    struct Entry {
        std::int64_t timestamp_ns = 0;
        std::string mask_path;
        bool valid = false;
    };

    static bool IsAbsolutePath(const std::string& path);
    static std::string ParentDirectory(const std::string& path);
    static std::string JoinPath(const std::string& parent, const std::string& child);

    Config config_;
    std::vector<Entry> entries_;
};

}  // namespace WPJ
