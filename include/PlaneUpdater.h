#pragma once

#include <State.h>

namespace WPJ {

class PlaneUpdater {
public:
    struct Config {
        double plane_rot_noise = 0.01;
        double plane_trans_noise = 0.01;
    };

    PlaneUpdater(const Config& config);

    bool UpdateState(StateVectorVW* state);

private:
    Config config_;
};

}  // namespace WPJ