#include <DynamicMaskProvider.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <unordered_map>

#include <glog/logging.h>

namespace WPJ {

namespace {

std::vector<std::string> SplitCsvLine(const std::string& line) {
    std::vector<std::string> values;
    std::stringstream stream(line);
    std::string value;
    while (std::getline(stream, value, ',')) {
        if (!value.empty() && value.back() == '\r') { value.pop_back(); }
        values.push_back(value);
    }
    return values;
}

}  // namespace

DynamicMaskProvider::DynamicMaskProvider(const Config& config) : config_(config) {
    if (config_.max_time_diff_s < 0.) {
        LOG(ERROR) << "[DynamicMask] max_time_diff_s must be non-negative.";
        return;
    }
    if (config_.manifest_path.empty()) {
        LOG(ERROR) << "[DynamicMask] manifest path is empty.";
        return;
    }
    std::ifstream stream(config_.manifest_path);
    if (!stream.is_open()) {
        LOG(ERROR) << "[DynamicMask] failed to open manifest: " << config_.manifest_path;
        return;
    }

    std::string line;
    if (!std::getline(stream, line)) {
        LOG(ERROR) << "[DynamicMask] manifest is empty: " << config_.manifest_path;
        return;
    }
    const auto header = SplitCsvLine(line);
    std::unordered_map<std::string, size_t> columns;
    for (size_t index = 0; index < header.size(); ++index) {
        columns[header[index]] = index;
    }
    for (const char* required : {"camera_timestamp_ns", "mask_file", "valid"}) {
        if (columns.count(required) == 0) {
            LOG(ERROR) << "[DynamicMask] manifest missing column: " << required;
            return;
        }
    }

    const std::string parent = ParentDirectory(config_.manifest_path);
    while (std::getline(stream, line)) {
        if (line.empty()) { continue; }
        const auto values = SplitCsvLine(line);
        const size_t timestamp_column = columns["camera_timestamp_ns"];
        const size_t file_column = columns["mask_file"];
        const size_t valid_column = columns["valid"];
        if (timestamp_column >= values.size() || file_column >= values.size() ||
            valid_column >= values.size()) {
            LOG(WARNING) << "[DynamicMask] skip malformed manifest row.";
            continue;
        }
        try {
            Entry entry;
            entry.timestamp_ns = std::stoll(values[timestamp_column]);
            entry.mask_path = IsAbsolutePath(values[file_column])
                                  ? values[file_column]
                                  : JoinPath(parent, values[file_column]);
            entry.valid = std::stoi(values[valid_column]) != 0;
            entries_.push_back(entry);
        } catch (const std::exception& error) {
            LOG(WARNING) << "[DynamicMask] skip invalid row: " << error.what();
        }
    }
    std::sort(entries_.begin(), entries_.end(),
              [](const Entry& first, const Entry& second) {
                  return first.timestamp_ns < second.timestamp_ns;
              });
    LOG(INFO) << "[DynamicMask] loaded " << entries_.size() << " entries from "
              << config_.manifest_path;
}

bool DynamicMaskProvider::LoadMask(double timestamp_s, const cv::Size& image_size,
                                   cv::Mat* class_mask, double* time_diff_s) const {
    if (class_mask == nullptr || entries_.empty()) { return false; }
    const std::int64_t query_ns = static_cast<std::int64_t>(std::llround(timestamp_s * 1e9));
    const auto lower = std::lower_bound(
        entries_.begin(), entries_.end(), query_ns,
        [](const Entry& entry, std::int64_t value) { return entry.timestamp_ns < value; });

    const Entry* best = nullptr;
    if (lower != entries_.end()) { best = &(*lower); }
    if (lower != entries_.begin()) {
        const Entry* previous = &(*(lower - 1));
        if (best == nullptr ||
            std::llabs(previous->timestamp_ns - query_ns) <
                std::llabs(best->timestamp_ns - query_ns)) {
            best = previous;
        }
    }
    if (best == nullptr || !best->valid) { return false; }
    const double difference_s = std::abs(static_cast<double>(best->timestamp_ns - query_ns)) * 1e-9;
    if (time_diff_s != nullptr) { *time_diff_s = difference_s; }
    if (difference_s > config_.max_time_diff_s) { return false; }

    cv::Mat loaded = cv::imread(best->mask_path, cv::IMREAD_GRAYSCALE);
    if (loaded.empty()) {
        LOG(ERROR) << "[DynamicMask] failed to read mask: " << best->mask_path;
        return false;
    }
    if (loaded.size() != image_size) {
        cv::resize(loaded, *class_mask, image_size, 0., 0., cv::INTER_NEAREST);
    } else {
        *class_mask = loaded;
    }
    return true;
}

bool DynamicMaskProvider::IsAbsolutePath(const std::string& path) {
    if (path.empty()) { return false; }
    if (path[0] == '/' || path[0] == '\\') { return true; }
    return path.size() > 1 && path[1] == ':';
}

std::string DynamicMaskProvider::ParentDirectory(const std::string& path) {
    const size_t split = path.find_last_of("/\\");
    return split == std::string::npos ? std::string(".") : path.substr(0, split);
}

std::string DynamicMaskProvider::JoinPath(const std::string& parent,
                                          const std::string& child) {
    if (parent.empty() || parent == ".") { return child; }
    const char last = parent.back();
    return parent + ((last == '/' || last == '\\') ? "" : "/") + child;
}

}  // namespace WPJ
