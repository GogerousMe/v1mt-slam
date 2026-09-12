#pragma once

#include <deque>

#include <Eigen/Core>

#include <State.h>
#include <MeasureType.h>

namespace WPJ {

class GpsVisual { // gps_visual_
public:
    GpsVisual(const Eigen::Vector3d& C_p_Gps);
    
    void SetInitLonLatHei(const Eigen::Vector3d &init_lon_lat_hei);

    bool GetInitLonLatHei(Eigen::Vector3d* init_lon_lat_hei);

    Eigen::Vector3d ConvertLonLatHeiToENU(const Eigen::Vector3d& init_long_lat_hei, 
                                      const Eigen::Vector3d& point_long_lat_hei);

private:
    Eigen::Vector3d C_p_Gps_;

    Eigen::Vector3d init_lon_lat_hei_;          // 系统原点经纬度
    bool init_set = false;
    
};




}  // namespace WPJ