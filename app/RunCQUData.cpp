#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <glog/logging.h>
#include <opencv2/opencv.hpp>

#include <Visualizer.h>
#include <FilterFusionSystem.h>

namespace {

inline void StripCr(std::string* text) {
    if (!text->empty() && text->back() == '\r') {
        text->pop_back();
    }
}

bool LoadSensorData(const std::string& file_path,
                    std::unordered_map<std::string, std::string>* time_data_map) {
    std::ifstream file(file_path);
    if (!file.is_open()) {
        LOG(ERROR) << "[LoadSensorData]: Failed to open file: " << file_path;
        return false;
    }

    std::string line_str, time_str;
    while (std::getline(file, line_str)) {
        StripCr(&line_str);
        if (line_str.empty()) { continue; }
        std::stringstream ss(line_str);
        if (!std::getline(ss, time_str, ',')) { continue; }
        time_data_map->emplace(time_str, line_str);
    }
    return true;
}

}  // namespace

// 1. Config file.
// 2. Dataset folder.
// 3. Optional maximum number of successfully loaded camera images.
int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) {
        LOG(ERROR) << "[main]: Please input param_file, data_folder, "
                   << "and optional max_images.";
        return EXIT_FAILURE;
    }

    FLAGS_minloglevel = 1;
    const std::string param_file = argv[1];
    const std::string data_folder = argv[2];
    size_t max_images = 0;
    if (argc == 4) {
        try {
            const long long parsed = std::stoll(argv[3]);
            if (parsed <= 0) { throw std::invalid_argument("non-positive"); }
            max_images = static_cast<size_t>(parsed);
        } catch (const std::exception&) {
            LOG(ERROR) << "[main]: max_images must be a positive integer.";
            return EXIT_FAILURE;
        }
    }

    WPJ::FilterFusionSystem FilterFusion_sys(param_file);

    std::unordered_map<std::string, std::string> time_encoder_map;
    if (!LoadSensorData(data_folder + "/encoder.csv", &time_encoder_map)) {
        LOG(ERROR) << "[main]: Failed to load encoder data.";
        return EXIT_FAILURE;
    }

    std::unordered_map<std::string, std::string> time_imu_map;
    if (!LoadSensorData(data_folder + "/imu_data.csv", &time_imu_map)) {
        LOG(ERROR) << "[main]: Failed to load imu data.";
        return EXIT_FAILURE;
    }

    std::unordered_map<std::string, std::string> time_gps_map;
    if (!LoadSensorData(data_folder + "/rtk_data.csv", &time_gps_map)) {
        LOG(WARNING) << "[main]: rtk_data.csv unavailable; continuing without GPS visualization.";
    }

    std::ifstream file_data_stamp(data_folder + "/data_stamp.csv");
    if (!file_data_stamp.is_open()) {
        LOG(ERROR) << "[main]: Failed to open data_stamp.csv.";
        return EXIT_FAILURE;
    }

    std::vector<std::string> line_data_vec;
    line_data_vec.reserve(8);
    std::string line_str, value_str;
    size_t image_event_count = 0;
    size_t loaded_image_count = 0;
    size_t missing_image_count = 0;

    while (std::getline(file_data_stamp, line_str)) {
        StripCr(&line_str);
        if (line_str.empty()) { continue; }
        line_data_vec.clear();
        std::stringstream ss(line_str);
        while (std::getline(ss, value_str, ',')) {
            line_data_vec.push_back(value_str);
        }
        if (line_data_vec.size() < 2) { continue; }

        constexpr double kToSecond = 1e-9;
        const std::string& time_str = line_data_vec[0];
        double timestamp = 0.0;
        try {
            timestamp = std::stod(time_str) * kToSecond;
        } catch (const std::exception&) {
            continue;
        }

        const std::string& sensor_type = line_data_vec[1];

        if (sensor_type == "/ascamera_hp60c_ln_1/rgb/image0") {
            ++image_event_count;
            const std::string img_file = data_folder + "/imagesave/" + time_str + ".jpg";
            // CQU imagesave/*.jpg are standard 3-channel RGB JPEGs (640x480), not Bayer raw.
            const cv::Mat gray_img = cv::imread(img_file, cv::IMREAD_GRAYSCALE);
            if (gray_img.empty()) {
                ++missing_image_count;
                LOG(WARNING) << "[main]: Missing or unreadable image at time: " << time_str;
                continue;
            }
            ++loaded_image_count;
            FilterFusion_sys.FeedImageData(timestamp, gray_img);
            if (max_images > 0 && loaded_image_count >= max_images) {
                break;
            }
        } else if (sensor_type == "/imu_data") {
            auto it = time_imu_map.find(time_str);
            if (it == time_imu_map.end()) { continue; }
            std::stringstream imu_ss(it->second);
            line_data_vec.clear();
            while (std::getline(imu_ss, value_str, ',')) { line_data_vec.push_back(value_str); }
            if (line_data_vec.size() < 4) { continue; }
            try {
                const double wz = std::stod(line_data_vec[3]);
                FilterFusion_sys.FeedIMUData(timestamp, wz);
            } catch (const std::exception&) {
                continue;
            }
        } else if (sensor_type == "/lr_wheel_fb") {
            auto it = time_encoder_map.find(time_str);
            if (it == time_encoder_map.end()) { continue; }
            std::stringstream enc_ss(it->second);
            line_data_vec.clear();
            while (std::getline(enc_ss, value_str, ',')) { line_data_vec.push_back(value_str); }
            if (line_data_vec.size() < 3) { continue; }
            try {
                const double left_enc_cnt = std::stod(line_data_vec[1]);
                const double right_enc_cnt = std::stod(line_data_vec[2]);
                FilterFusion_sys.FeedWheelData(timestamp, left_enc_cnt, right_enc_cnt);
            } catch (const std::exception&) {
                continue;
            }
        } else if (sensor_type == "/fix") {
            auto it = time_gps_map.find(time_str);
            if (it == time_gps_map.end()) { continue; }
            std::stringstream gps_ss(it->second);
            line_data_vec.clear();
            while (std::getline(gps_ss, value_str, ',')) { line_data_vec.push_back(value_str); }
            if (line_data_vec.size() < 4) { continue; }
            try {
                const double lat = std::stod(line_data_vec[1]);
                const double lon = std::stod(line_data_vec[2]);
                const double hei = std::stod(line_data_vec[3]);
                FilterFusion_sys.FeedGpsData(timestamp, lon, lat, hei);
            } catch (const std::exception&) {
                continue;
            }
        }
    }

    std::cout << "[RunSummary] image_events=" << image_event_count
              << " loaded_images=" << loaded_image_count
              << " missing_images=" << missing_image_count << std::endl;
    return 0;
}
