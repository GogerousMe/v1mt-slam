#include <fstream>
#include <stdexcept>
#include <string>

#include <glog/logging.h>
#include <opencv2/opencv.hpp>

#include <Visualizer.h>
#include <FilterFusionSystem.h>


bool LoadSensorData(const std::string& encoder_file_path, std::unordered_map<std::string, std::string>* time_data_map) {
    // 打开编码器文件
    std::ifstream encoder_file(encoder_file_path);
    if (!encoder_file.is_open()) {
        LOG(ERROR) << "[LoadSensorData]: Failed to open encoder file.";
        return false;
    } 

    std::string line_str, time_str;
    // 逐行读取数据，并将每一行的内容存储在字符串变量 line_str 中
    // eg ss = "timestamp,left_wheel_pulse,right_wheel_pulse,left_wheel_speed,right_wheel_speed"
    while (std::getline(encoder_file, line_str)) {
        std::stringstream ss(line_str);
        // 通过使用 std::getline() 函数从 ss 中提取出逗号 ',' 之前的部分
        if (!std::getline(ss, time_str, ',')) {
            LOG(ERROR) << "[LoadSensorData]: Find a bad line in the encoder file.: " << line_str;
            return false;
        }

        // 将时间戳和整行数据插入到时间-数据映射中
        // map容器：键-时间戳time_str 值-整行字符串line_str
        time_data_map->emplace(time_str, line_str);
    }

    return true;
}

// 1. Config file.
// 2. Dataset folder.
// 3. Optional maximum number of successfully loaded stereo source images.
int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) {
        LOG(ERROR) << "[main]: Please input param_file, data_folder, "
                   << "and optional max_stereo_images.";
        return EXIT_FAILURE;
    }

    FLAGS_minloglevel = 1;
    const std::string param_file = argv[1];
    const std::string data_folder = argv[2];
    size_t max_stereo_images = 0;
    if (argc == 4) {
        try {
            const long long parsed = std::stoll(argv[3]);
            if (parsed <= 0) { throw std::invalid_argument("non-positive"); }
            max_stereo_images = static_cast<size_t>(parsed);
        } catch (const std::exception&) {
            LOG(ERROR) << "[main]: max_stereo_images must be a positive integer.";
            return EXIT_FAILURE;
        }
    }

    // 1 Create FilterFusion system.
    WPJ::FilterFusionSystem FilterFusion_sys(param_file);
    // 2 Load all encoder data to buffer.
    // 2.1 加载编码器数据
    std::unordered_map<std::string, std::string> time_encoder_map;
    if (!LoadSensorData(data_folder + "/sensor_data/encoder.csv", &time_encoder_map)) {
        LOG(ERROR) << "[main]: Failed to load encoder data.";
        return EXIT_FAILURE;
    } 

    // 2.2 加载imu数据
    std::unordered_map<std::string, std::string> time_imu_map;
    if (!LoadSensorData(data_folder + "/sensor_data/xsens_imu.csv", &time_imu_map)) {
        LOG(ERROR) << "[main]: Failed to load imu data.";
        return EXIT_FAILURE;
    } 

    // 2.3 加载rtk数据
    std::unordered_map<std::string, std::string> time_gps_map;
    if (!LoadSensorData(data_folder + "/sensor_data/gps.csv", &time_gps_map)) {
        LOG(ERROR) << "[main]: Failed to load gps data.";
        return EXIT_FAILURE;
    } 

    std::ifstream file_data_stamp(data_folder + "/sensor_data/data_stamp.csv");
    if (!file_data_stamp.is_open()) {
        LOG(ERROR) << "[main]: Failed to open data_stamp file.";
        return EXIT_FAILURE;
    }

    std::vector<std::string> line_data_vec;
    line_data_vec.reserve(3);
    std::string line_str, value_str;
    size_t stereo_event_count = 0;
    size_t loaded_image_count = 0;
    size_t missing_image_count = 0;
    // 根据总时间戳对应的数据类型进行选择，然后分别提取喂给融合系统
    while (std::getline(file_data_stamp, line_str)) {
        line_data_vec.clear();
        std::stringstream ss(line_str);     // "timestamp,topic"
        while (std::getline(ss, value_str, ',')) { 
            line_data_vec.push_back(value_str);     // line_data_vec[0] = "timestamp" line_data_vec[1] = "topic"
        }

        constexpr double kToSecond = 1e-9;          // ROS数据格式为纳秒ns
        const std::string& time_str = line_data_vec[0];
        
        try {
            const double timestamp = std::stod(time_str) * kToSecond;
        } catch (const std::invalid_argument& e) {
            // std::cerr << "无效的输入: 不能转换为double, 跳过" << std::endl;
            continue;  // 跳出当前循环迭代
        } catch (const std::out_of_range& e) {
            // std::cerr << "范围错误: 数值超出double类型的表示范围, 跳过" << std::endl;
            continue;  // 跳出当前循环迭代
        }
        const double timestamp = std::stod(time_str) * kToSecond;

        const std::string& sensor_type = line_data_vec[1];

        if (sensor_type == "stereo") {
            // Stop at the boundary before the next image.  Sensor records after
            // the Nth image have therefore had a chance to synchronize and
            // process that image before the loop exits.
            if (max_stereo_images > 0 && loaded_image_count >= max_stereo_images) {
                std::cout << "[RunLimit] reached max_stereo_images="
                          << max_stereo_images << std::endl;
                break;
            }
            ++stereo_event_count;
            const std::string img_file = data_folder + "/image/stereo_left/" + time_str + ".png";
            const cv::Mat raw_image = cv::imread(img_file, CV_LOAD_IMAGE_ANYDEPTH);
            if (raw_image.empty()) {
                ++missing_image_count;
                LOG(ERROR) << "[main]: Failed to open image at time: " << time_str;
                continue;
                // return EXIT_FAILURE;
            }
            ++loaded_image_count;
            // Convert raw image to color image.
            cv::Mat color_img;
            cv::cvtColor(raw_image, color_img, cv::COLOR_BayerRG2RGB);

            // Convert raw image to gray image.
            cv::Mat gray_img;
            cv::cvtColor(color_img, gray_img, cv::COLOR_RGB2GRAY);

            // Feed image to system.
            FilterFusion_sys.FeedImageData(timestamp, gray_img);
        }

        if (sensor_type == "imu") {
            if(time_imu_map.find(time_str) == time_imu_map.end()){
                LOG(ERROR) << "[main]: Failed to find encoder data at time: " << time_str;
                return EXIT_FAILURE;
                // continue;
            }
            const std::string& imu_str = time_imu_map.at(time_str);
            std::stringstream imu_ss(imu_str);      // "1717504491395809024,568125,565414,0.0,0.0"
            line_data_vec.clear();
            while (std::getline(imu_ss, value_str, ',')) { line_data_vec.push_back(value_str); }

            const double wx = std::stod(line_data_vec[8]);    // 17列: ts,q0,q1,q2,q3,roll,pitch,yaw(deg),wx,wy,wz,ax,ay,az,mx,my,mz
            const double wy = std::stod(line_data_vec[9]);    // wy (rad/s)
            const double wz = std::stod(line_data_vec[10]);   // wz (rad/s)

            // Feed imu data to system
            FilterFusion_sys.FeedIMUData(timestamp, wz);
        }

        if (sensor_type == "encoder") {
            
            if (time_encoder_map.find(time_str) == time_encoder_map.end()) {
                LOG(ERROR) << "[main]: Failed to find encoder data at time: " << time_str;
                // return EXIT_FAILURE;
                continue;
            }
            const std::string& encoder_str = time_encoder_map.at(time_str);
            std::stringstream enc_ss(encoder_str);      // "1717504491395809024,568125,565414,0.0,0.0"
            line_data_vec.clear();
            while (std::getline(enc_ss, value_str, ',')) { line_data_vec.push_back(value_str); }

            const double left_enc_cnt = std::stod(line_data_vec[1]);
            const double right_enc_cnt = std::stod(line_data_vec[2]);

            // Feed wheel data to system.
            FilterFusion_sys.FeedWheelData(timestamp, left_enc_cnt, right_enc_cnt);
        }

        if (sensor_type == "gps") {
            if (time_gps_map.find(time_str) == time_gps_map.end()) {
                LOG(ERROR) << "[main]: Failed to find gps data at time: " << time_str;
                return EXIT_FAILURE;
            }
            const std::string& gps_str = time_gps_map.at(time_str);
            std::stringstream gps_ss(gps_str);
            line_data_vec.clear();
            while (std::getline(gps_ss, value_str, ',')) { line_data_vec.push_back(value_str); }

            const double lat = std::stod(line_data_vec[1]);     // 纬度
            const double lon = std::stod(line_data_vec[2]);     // 经度
            const double hei = std::stod(line_data_vec[3]);     // 海拔高度

            // 画出gps数据
            FilterFusion_sys.FeedGpsData(timestamp, lon, lat, hei);
        }
    }

    std::cout << "this work is finshed" << std::endl;
    std::cout << "[RunSummary] stereo_events=" << stereo_event_count
              << " loaded_images=" << loaded_image_count
              << " missing_images=" << missing_image_count
              << " max_stereo_images=" << max_stereo_images << std::endl;
    // Batch dataset processing must exit normally so trajectory.txt is fully
    // flushed and closed. Waiting for console input caused headless runs to be
    // terminated with Ctrl+C, which could leave the final record truncated.
    return EXIT_SUCCESS;
}
