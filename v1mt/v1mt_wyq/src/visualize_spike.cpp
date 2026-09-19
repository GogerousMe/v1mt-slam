#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <sstream>
#include <chrono>
#include <thread>
#include <opencv2/opencv.hpp>

void processSingleFrame(const std::string& line, int frameIndex, int height, int width, int frameDur, int nrDir) {
    auto start = std::chrono::steady_clock::now();

    int totalNeurons = height * width * nrDir;
    std::istringstream iss(line);
    std::vector<int> frameData;
    int val;
    while (iss >> val) {
        int hzVal = static_cast<int>(std::ceil(val * 1000.0 / frameDur));
        frameData.push_back(hzVal);
    }
    while (frameData.size() < static_cast<size_t>(totalNeurons)) {
        frameData.push_back(0);
    }

    std::vector<cv::Mat> directionMaps;
    for (int dir = 0; dir < nrDir; ++dir) {
        cv::Mat mat(height, width, CV_32F);
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                int index = dir * height * width + y * width + x;
                mat.at<float>(y, x) = static_cast<float>(frameData[index]);
            }
        }
        directionMaps.push_back(mat);
    }

    cv::Mat combined, normImg, colorImg;
    cv::hconcat(directionMaps, combined);
    cv::normalize(combined, normImg, 0, 255, cv::NORM_MINMAX);
    normImg.convertTo(normImg, CV_8U);
    cv::applyColorMap(normImg, colorImg, cv::COLORMAP_JET);
    cv::imshow("Spike Heatmap", colorImg);

    auto end = std::chrono::steady_clock::now();
    int elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    std::cout << "[Frame " << frameIndex << "] Displayed in " << elapsed << " ms." << std::endl;

    if (cv::waitKey(10) == 27) exit(0);  // ESC 退出
}


void visualizeSpikeRealtime(const std::string& spikePath, int height, int width, int frameDur, int nrDir) {
    std::ifstream infile(spikePath, std::ios::in);
    if (!infile.is_open()) {
        std::cerr << "Failed to open file: " << spikePath << std::endl;
        return;
    }

    std::streampos lastPos = 0;
    int frameIndex = 0;

    std::string line;
    while (true) {
        infile.clear(); // 清除可能的 eof 标志
        infile.seekg(lastPos); // 定位到上次读取位置

        bool newFrame = false;
        while (std::getline(infile, line)) {
            newFrame = true;
            // lastPos = infile.tellg(); // 更新读取位置
            std::streampos pos = infile.tellg();
            if (pos != -1)
            {
                lastPos = pos;
            }

            processSingleFrame(line, frameIndex, height, width, frameDur, nrDir);
            frameIndex++;
        }

        if (!newFrame) {
            std::cout << "[Info] No new frame. Waiting..." << std::endl;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }
}
int main() {
    std::string spikeFile = "/home/cccchuaaaa/git/CARLsim6/projects/v1mt_wyq/results/dataProcessedTXT/spk_MT1CDS.txt";
    int height = 80;
    int width = 80;
    int frameDur = 50;
    int nrDir = 8;

    visualizeSpikeRealtime(spikeFile, height, width, frameDur, nrDir);
    return 0;
}
