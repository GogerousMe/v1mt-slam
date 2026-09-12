#include <GpsTransENU.h>

#include <Eigen/Dense>
#include <glog/logging.h>

#include <LocalCartesian.hpp>

namespace WPJ {


// 初始点的经度、纬度和高程  目标点的经度、纬度和高程
Eigen::Vector3d GpsVisual::ConvertLonLatHeiToENU(const Eigen::Vector3d& init_long_lat_hei, 
                                      const Eigen::Vector3d& point_long_lat_hei) {
    Eigen::Vector3d point_enu;
    static GeographicLib::LocalCartesian local_cartesian;
    local_cartesian.Reset(init_long_lat_hei(1), init_long_lat_hei(0), init_long_lat_hei(2));
    local_cartesian.Forward(point_long_lat_hei(1), point_long_lat_hei(0), point_long_lat_hei(2), 
                            point_enu.data()[0], point_enu.data()[1], point_enu.data()[2]);
    
    return point_enu;
}

// Eigen::Vector3d ConvertENUToLonLatHei(const Eigen::Vector3d& init_long_lat_hei, 
//                                       const Eigen::Vector3d& point_enu) {
//     Eigen::Vector3d point_long_lat_hei;
//     static GeographicLib::LocalCartesian local_cartesian;
//     local_cartesian.Reset(init_long_lat_hei(1), init_long_lat_hei(0), init_long_lat_hei(2));
//     local_cartesian.Reverse(point_enu(0), point_enu(1), point_enu(2), 
//                             point_long_lat_hei.data()[1], point_long_lat_hei.data()[0], point_long_lat_hei.data()[2]);                            
    
//     return point_long_lat_hei;
// }


GpsVisual::GpsVisual(const Eigen::Vector3d& C_p_Gps) : C_p_Gps_(C_p_Gps) { }


    
void GpsVisual::SetInitLonLatHei(const Eigen::Vector3d &init_lon_lat_hei) {
    init_lon_lat_hei_ = init_lon_lat_hei;
    init_set = true;
}

bool GpsVisual::GetInitLonLatHei(Eigen::Vector3d* init_lon_lat_hei) {
    *init_lon_lat_hei = init_lon_lat_hei_;
    return init_set;
}

}  // namespace FilterFusion