/*
 * Copyright (c) 2013 Regents of the University of California. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * 3. The names of its contributors may not be used to endorse or promote
 *    products derived from this software without specific prior written
 *    permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 * "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 * LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
 * A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
 * LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
 * NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 * *********************************************************************************************** *
 * CARLsim
 * created by: 		(MDR) Micah Richert, (JN) Jayram M. Nageswaran
 * maintained by:	(MA) Mike Avery <averym@uci.edu>, (MB) Michael Beyeler <mbeyeler@uci.edu>,
 *					(KDC) Kristofor Carlson <kdcarlso@uci.edu>
 *
 */
#include <carlsim.h>
#include <motion_energy_speck.h>
using MotionEnergy = MotionEnergySpeck;
#include <visual_stimulus.h>
#include "v1mt_network_config.h"

#include <vector>
#include <cassert>

#include <cstdio>

#include <iostream>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <chrono>
#include <cstdint>
#include <string>

// the dimension of the input stimulus
#define nrX (144)
#define nrY (108)

#define poolCDSsz 3
float poolCDSfilt[poolCDSsz] = {0.7866,0.1065,0.0003};
// the spatial pooling filter for MT PDS cells
#define poolPDSsz 10
float poolPDSfilt[poolPDSsz] = {0.1330,0.1258,0.1065,0.0807,0.0547,0.0332,0.0180,0.0087,0.0038,0.0015};

#define FAST_EXP_BUF_SIZE 100
#define FAST_EXP_MAX_STD 1.0
float fast_exp_buf[FAST_EXP_BUF_SIZE] = {-1};
float fast_exp(float x) {
	if (fast_exp_buf[0] == -1) {
		for (int i=0;i<FAST_EXP_BUF_SIZE;i++)
			fast_exp_buf[i] = expf(-2.0*i*FAST_EXP_MAX_STD/FAST_EXP_BUF_SIZE);
	}
	x = -x;
	return (x<FAST_EXP_MAX_STD)?fast_exp_buf[(int)(x/FAST_EXP_MAX_STD*FAST_EXP_BUF_SIZE)]:0;
}


/*
6中的速度矩阵
8 directions in 45deg increments (right, up-right, up, up-left, left, down-left, down, down-right)
*/
// 1.5 px/fr
float motionProj1[28][8] = {
	{ 0.002719,  0.011644, -0.002266, -0.094267, -0.088188, -0.021185, -0.097296, -0.081224},
	{-0.023337, -0.106719, -0.077625,  0.007519,  0.015789, -0.006119, -0.100403, -0.080257},
	{ 0.002680, -0.081351, -0.101069, -0.017226, -0.080847, -0.101749, -0.007590,  0.013499},
	{-0.105574, -0.075236,  0.004742,  0.012976, -0.014051, -0.107587, -0.074961, -0.019999},
	{-0.101953, -0.078081, -0.011287, -0.098204, -0.084890,  0.000210,  0.010038, -0.012016},
	{ 0.013383,  0.006850, -0.065943, -0.111274, -0.019242, -0.057148, -0.114513, -0.024744},
	{-0.061140,  0.005103,  0.009873, -0.040867, -0.119077, -0.040599, -0.024648, -0.118630},
	{-0.044083, -0.024613, -0.117431, -0.058263,  0.008179,  0.011178, -0.041624, -0.123260},
	{-0.117735, -0.024345,  0.008927, -0.001303, -0.081491, -0.104572, -0.007043, -0.067123},
	{-0.112299, -0.007929, -0.052488, -0.116908, -0.030257,  0.009875,  0.000031, -0.080050},
	{ 0.005659, -0.038535, -0.118830, -0.041564, -0.003097, -0.109397, -0.074442, -0.001213},
	{-0.058675, -0.117962, -0.014533, -0.012484, -0.117591, -0.062163,  0.000398,  0.002208},
	{ 0.018759, -0.114775, -0.072420, -0.015796, -0.024858, -0.096423, -0.092574,  0.055902},
	{ 0.186206,  0.066666, -0.093901, -0.083400, -0.050103, -0.073462, -0.098693,  0.033705},
	{-0.080118, -0.054913, -0.083459, -0.089374,  0.073523,  0.196686,  0.042820, -0.099633},
	{ 0.054765,  0.196021,  0.053990, -0.096637, -0.079803, -0.052328, -0.079579, -0.097683},
	{-0.092917,  0.065871,  0.209082,  0.069072, -0.091233, -0.083159, -0.057583, -0.084435},
	{-0.080172, -0.094335,  0.051800,  0.212371,  0.093687, -0.080371, -0.086343, -0.058694},
	{-0.098998, -0.072622, -0.059005, -0.090925, -0.063341,  0.128669,  0.208913,  0.022446},
	{-0.060042, -0.079222, -0.091489,  0.056837,  0.222364,  0.105811, -0.074728, -0.087321},
	{ 0.017240, -0.093537, -0.070377, -0.061221, -0.093369, -0.052045,  0.145020,  0.205317},
	{ 0.286286,  0.081896, -0.036612, -0.052630, -0.051398, -0.018586,  0.133449,  0.321045},
	{-0.022913,  0.104241,  0.296008,  0.312626,  0.130534, -0.012370, -0.046058, -0.046925},
	{ 0.125102,  0.308023,  0.301202,  0.114413, -0.017407, -0.044594, -0.042965, -0.011909},
	{ 0.326466,  0.292408,  0.103527, -0.017697, -0.041094, -0.038607,  0.005764,  0.158558},
	{-0.041630, -0.020604,  0.094234,  0.286191,  0.333461,  0.167671,  0.008501, -0.038692},
	{ 0.090092, -0.015961, -0.038161, -0.032698,  0.027051,  0.193491,  0.340642,  0.274792},
	{-0.027770, -0.037982, -0.026487,  0.060731,  0.246749,  0.348872,  0.225464,  0.046336},
};
// 0.125 px/fr
float motionProj2[28][8] = {
	{-0.000000,  0.897296,  0.353176,  0.000000,  0.000000,  1.209524,  0.285543,  0.265591},
	{ 1.029417,  0.000000,  0.000000,  0.000000,  0.620836,  0.000000,  0.188835,  0.246830},
	{-0.108047, -0.000000, -0.000000,  0.929848, -0.197093, -0.000000,  0.000000,  0.508013},
	{ 0.000000,  0.000000,  0.000000,  0.367456,  0.197863,  0.000000, -0.000000,  0.859015},
	{ 0.000000,  0.000000,  1.229100,  0.000000,  0.000000,  0.000000,  0.738794,  0.271190},
	{ 0.000000, -0.410008, -0.247282, -0.086121,  0.462063, -0.271767, -0.182609, -0.182525},
	{ 0.000000, -0.263183, -0.099207, -0.088605,  0.000000, -0.000000,  0.174004, -0.096171},
	{ 0.000000,  0.278772, -0.000000, -0.140555, -0.146193, -0.000000, -0.000000, -0.109096},
	{-0.201618, -0.000000,  0.000000, -0.193351, -0.268166, -0.162138,  0.555250, -0.276805},
	{-0.151171,  0.360803, -0.466397, -0.178297, -0.186825, -0.000000, -0.475992, -0.326441},
	{-0.000000, -0.000000, -0.000000, -0.277033,  0.374329, -0.000000, -0.210372, -0.264749},
	{-0.000000, -0.000000,  0.000000,  0.000000, -0.000000, -0.000000, -0.180506, -0.239941},
	{-0.395916, -0.000000, -0.195059, -0.224185, -0.413778, -0.191141, -0.156726, -0.000000},
	{-0.147002, -0.285356, -0.156458, -0.103351, -0.243213, -0.128499, -0.195833, -0.280861},
	{-0.189982, -0.737936, -0.455772, -0.300128, -0.382581, -0.523640, -0.524815, -0.397732},
	{ 0.000000,  0.000000,  0.287464,  0.000000,  0.200886,  0.000000,  0.338290,  0.285218},
	{-0.101822, -0.298001, -0.479286, -0.185336, -0.174942, -0.190061, -0.451103, -0.143887},
	{ 0.000000, -0.000000, -0.000000, -0.190980, -0.000000, -0.000000, -0.000000, -0.230796},
	{ 0.000000,  0.293190,  0.000000,  0.000000,  0.172343,  0.000000,  0.000000,  0.210156},
	{-0.000000,  0.430281,  0.305841,  0.200276,  0.000000,  0.000000,  0.363526,  0.321661},
	{ 0.000000, -0.000000, -0.108791, -0.143990,  0.000000,  0.000000, -0.145709, -0.197730},
	{ 0.000000,  0.204758,  0.000000,  0.000000,  0.200794,  0.000000,  0.271457,  0.000000},
	{-0.000000,  0.332910,  0.286988,  0.000000,  0.155198,  0.000000,  0.329061,  0.300256},
	{-0.000000, -0.165435, -0.000000, -0.092666, -0.128557, -0.000000, -0.000000, -0.269069},
	{-0.097398, -0.000000, -0.208955, -0.130879, -0.082892, -0.000000, -0.212524, -0.000000},
	{-0.105448, -0.491387, -0.410388, -0.190047, -0.237196, -0.307983, -0.477275, -0.285832},
	{-0.218714, -0.380534, -0.261717, -0.160753, -0.338830, -0.255540, -0.277978, -0.161782},
	{ 0.000000,  0.364896,  0.000000,  0.000000,  0.240844,  0.000000,  0.297409,  0.000000}
};
// 9 px/fr
float motionProj3[28][8] = {
	{-4.864834, -4.867060, -4.823441, -4.740868, -4.646694, -4.603636, -4.662763, -4.786739},
	{-3.428012, -3.488151, -3.550758, -3.560310, -3.517467, -3.463406, -3.420058, -3.404072},
	{-0.000000, -0.000000, -0.000000, -0.000000, -0.000000, -0.000000, -0.000000, -0.000000},
	{-1.957444, -2.017401, -2.055229, -2.057289, -2.021035, -1.947560, -1.893333, -1.904727},
	{-3.979133, -3.925736, -3.877434, -3.860755, -3.871451, -3.888292, -3.926100, -3.978706},
	{ 1.948717,  1.963352,  2.010421,  2.063527,  2.077270,  2.045093,  1.995961,  1.960698},
	{ 1.629890,  1.580667,  1.557382,  1.570485,  1.611004,  1.649102,  1.673758,  1.672242},
	{ 1.784991,  1.784529,  1.721898,  1.625747,  1.555419,  1.550628,  1.617398,  1.718844},
	{ 2.012012,  1.975361,  1.945907,  1.935350,  1.941052,  1.955430,  1.983538,  2.016023},
	{ 3.419318,  3.451937,  3.429333,  3.357931,  3.269283,  3.215087,  3.236822,  3.329197},
	{ 1.741699,  1.776702,  1.808409,  1.802087,  1.766176,  1.738879,  1.725429,  1.724178},
	{ 1.588804,  1.642456,  1.666208,  1.648262,  1.603281,  1.552858,  1.526549,  1.541457},
	{ 3.138541,  3.164963,  3.161345,  3.130037,  3.093148,  3.071225,  3.073344,  3.100179},
	{ 0.000000,  0.000000,  1.099349,  1.180536,  1.181763,  1.126990,  0.000000,  0.000000},
	{ 5.539593,  5.543994,  5.485430,  5.362374,  5.208172,  5.140021,  5.240953,  5.428928},
	{-4.056137, -4.117032, -4.056287, -3.905148, -3.762848, -3.703982, -3.756792, -3.904550},
	{ 2.270790,  2.128664,  2.040068,  2.067253,  2.168129,  2.257849,  2.320046,  2.343929},
	{-0.000000, -0.000000, -0.000000, -0.000000, -0.000000, -0.000000, -0.000000, -0.000000},
	{-3.781555, -3.698213, -3.649388, -3.646792, -3.687281, -3.747849, -3.813056, -3.839367},
	{-4.309134, -4.343614, -4.415685, -4.477585, -4.459957, -4.384120, -4.318594, -4.299292},
	{-0.000000, -0.000000, -0.000000, -0.000000, -0.000000, -0.000000, -0.000000, -0.000000},
	{-3.010623, -3.110226, -3.151800, -3.137590, -3.097021, -3.040314, -2.977231, -2.948042},
	{-2.954503, -2.839443, -2.696440, -2.662777, -2.755236, -2.858274, -2.933426, -2.978990},
	{ 1.209452,  1.377843,  1.404586,  1.263931,  1.109909,  1.029849,  0.000000,  0.000000},
	{ 2.089420,  2.032800,  1.842197,  1.695787,  1.641550,  1.658555,  1.762882,  1.948551},
	{ 4.438072,  4.492991,  4.604519,  4.721339,  4.695153,  4.525393,  4.405185,  4.402908},
	{ 4.205318,  4.047975,  3.943128,  3.896789,  3.932025,  4.088749,  4.284825,  4.331347},
	{-3.438845, -3.446991, -3.378377, -3.223788, -3.010716, -2.916123, -3.067748, -3.308302}
};

// ----------------------------------------------------------------
// EventInput: loads ON/OFF frame pairs from events_to_onoff.py .bin
// Binary format: int32 W, int32 H, int32 N, float dur_ms,
//                then N * (ON[H*W] uint8 + OFF[H*W] uint8)
// ----------------------------------------------------------------
class EventInput {
public:
	EventInput() : width_(0), height_(0), numFrames_(0), frameDurMs_(50.0f) {}

	bool load(const char* path) {
		std::ifstream f(path, std::ios::binary);
		if (!f.is_open()) {
			fprintf(stderr, "[EventInput] ERROR: cannot open %s\n", path);
			return false;
		}
		int32_t header[3];
		float dur;
		f.read(reinterpret_cast<char*>(header), sizeof(header));
		f.read(reinterpret_cast<char*>(&dur), sizeof(dur));
		if (!f.good()) {
			fprintf(stderr, "[EventInput] ERROR: failed to read header\n");
			return false;
		}
		width_      = header[0];
		height_     = header[1];
		numFrames_  = header[2];
		frameDurMs_ = dur;

		if (width_ <= 0 || height_ <= 0 || numFrames_ <= 0) {
			fprintf(stderr, "[EventInput] ERROR: invalid dims %dx%dx%d\n",
			        width_, height_, numFrames_);
			return false;
		}

		size_t frameBytes = static_cast<size_t>(width_) * height_;
		size_t totalBytes = static_cast<size_t>(numFrames_) * 2 * frameBytes;

		onOff_.resize(numFrames_ * 2 * frameBytes);
		f.read(reinterpret_cast<char*>(onOff_.data()),
		       static_cast<std::streamsize>(totalBytes));
		if (!f.good()) {
			fprintf(stderr, "[EventInput] ERROR: short read (expected %zu bytes)\n",
			        totalBytes);
			return false;
		}
		f.close();
		fprintf(stdout, "[EventInput] loaded %d frames %dx%d\n",
		        numFrames_, width_, height_);
		return true;
	}

	unsigned char* getOnFrame(int i) {
		size_t frameBytes = static_cast<size_t>(width_) * height_;
		return onOff_.data() + i * 2 * frameBytes;
	}
	unsigned char* getOffFrame(int i) {
		size_t frameBytes = static_cast<size_t>(width_) * height_;
		return onOff_.data() + i * 2 * frameBytes + frameBytes;
	}

	int getWidth()     const { return width_; }
	int getHeight()    const { return height_; }
	int getLength()    const { return numFrames_; }
	int getChannels()  const { return 1; }
	float getFrameDurMs() const { return frameDurMs_; }

private:
	int width_;
	int height_;
	int numFrames_;
	float frameDurMs_;
	std::vector<unsigned char> onOff_;
};

class connectV1toMT: public ConnectionGenerator {
public:
	connectV1toMT(float weightScale, int standDev, float (*proj)[8], bool usePosWts) {
		this->weightScale = weightScale;
		this->standDev = standDev;
		this->proj = proj;
		this->usePosWts = usePosWts;
	}
	float weightScale;
	int standDev;
	float (*proj)[8];
	bool usePosWts;
	void connect(CARLsim* sim, int srcGrp, int i, int destGrp, int j, float& weight, float& maxWt, float& delay, bool& connected)
	{
		if (usePosWts) {
			connected = connected && (proj[i][j]>0);
			weight = proj[i][j]*weightScale;
		}
		else {
			connected = connected && (proj[i][j]<0);
			weight = -proj[i][j]*weightScale;
		}
		delay = 1;
	}
};
class connectGauss: public ConnectionGenerator {
public:
	connectGauss(int standDev, float weightScale, bool stayWithinPool) {
		this->standDev = standDev;
		this->weightScale = weightScale;
		this->stayWithinPool = stayWithinPool;
	}
	int standDev;
	float weightScale;
	bool stayWithinPool;
	void connect(CARLsim* sim, int srcGrp, int i, int destGrp, int j, float& weight, float& maxWt, float& delay, bool& connected)
	{
		int preX = i%(nrX);
		int preY = (i/nrX)%(nrY);
		int prePool = i/(nrX*nrY);

		int postX = j%(nrX);
		int postY = (j/nrX)%(nrY);
		int postPool = j/(nrX*nrY);

		float gaus = fast_exp(-((postX-preX)*(postX-preX)+(postY-preY)*(postY-preY))/(2*standDev*standDev));
		connected = (stayWithinPool && prePool==postPool || !stayWithinPool) && 2.0*rand()<gaus;
		weight = weightScale*gaus;
		delay = 1;
	}
};
class connectOneToOne: public ConnectionGenerator {
public:
	connectOneToOne(int preDim[3], int postDim[3], float weight, bool stayWithinPool) {
		nrXpre  = preDim[0];
		nrYpre  = preDim[1];
		nrXpost = postDim[0];
		nrYpost = postDim[1];
		this->weight = weight;
		this->stayWithinPool = stayWithinPool;
	}
	int nrXpre;
	int nrYpre;
	int nrXpost;
	int nrYpost;
	float weight;
	bool stayWithinPool;
	void connect(CARLsim* sim, int srcGrp, int i, int destGrp, int j, float& weight, float& maxWt, float& delay, bool& connected)
	{
		int preX     = i%nrXpre;
		int preY     = (i/nrXpre)%nrYpre;
		int prePool  = i/(nrXpre*nrYpre);
		int postX   = ((j%nrXpost)*nrXpre)/nrXpost;
		int postY   = (((j/nrYpost)%nrYpost)*nrYpre)/nrYpost;
		int postPool = j/(nrXpost*nrYpost);
		connected = preX==postX && preY==postY && (stayWithinPool && prePool==postPool || !stayWithinPool);
		weight = this->weight;
		delay = 1;
	}
};

int main(int argc, const char* argv[]) {
	using Clock = std::chrono::steady_clock;
	auto ms_since = [](const Clock::time_point& start,
	                   const Clock::time_point& end) -> double {
		return std::chrono::duration<double, std::milli>(end - start).count();
	};

	// ---------------- CONFIG STATE -------------------
	bool onGPU      = true;
	int  frameDurMs = 50;
	int  numDir     = 8;
	double speed   = 1.5;
	float synScale = 0.1;
	float omsThreshold = 0.80f;
	bool omsThresholdSet = false;
	float omsBgKeep = 0.1f;
	float eventGain = 2.0f;
	float omsTauMem = 0.02f;
	int omsCenterSize = 8;
	bool omsCenterSizeSet = false;
	float omsCenterSigma = 1.0f;
	bool omsCenterSigmaSet = false;
	int omsSurroundSize = 8;
	bool omsSurroundSizeSet = false;
	float omsSurroundSigma = 4.0f;
	bool omsSurroundSigmaSet = false;
	struct OmsScaleConfig {
		int centerSize;
		float centerSigma;
		int surroundSize;
		float surroundSigma;
		float threshold;
	};
	OmsScaleConfig omsScales[3] = {
		{8, 1.0f, 8, 4.0f, 0.80f},
		{8, 1.0f, 8, 4.0f, 0.80f},
		{8, 1.0f, 8, 4.0f, 0.80f}
	};
	MotionEnergy::OmsMode omsMode = MotionEnergy::OMS_PRE_GATE;
	const char* omsMaskOut = nullptr;
	bool omsDebug = false;
	int omsDebugInterval = 1;
	const char* omsDebugPrefix = "oms_debug";
	const char* spikeOutput = "DEFAULT";

	// Source of input: --events <bin> or legacy .dat file
	bool eventMode = false;
	const char* eventPath = nullptr;
	const char* datPath   = "input/car_108x108x700.dat";

	for (int a = 1; a < argc; a++) {
		if (strcmp(argv[a], "--events") == 0 && a + 1 < argc) {
			eventMode = true;
			eventPath = argv[++a];
		} else if (strcmp(argv[a], "--frame-ms") == 0 && a + 1 < argc) {
			frameDurMs = atoi(argv[++a]);
		} else if (strcmp(argv[a], "--speed") == 0 && a + 1 < argc) {
			speed = atof(argv[++a]);
		} else if (strcmp(argv[a], "--syn-scale") == 0 && a + 1 < argc) {
			synScale = atof(argv[++a]);
		} else if (strcmp(argv[a], "--oms-threshold") == 0 && a + 1 < argc) {
			omsThreshold = static_cast<float>(atof(argv[++a]));
			omsThresholdSet = true;
		} else if (strcmp(argv[a], "--oms-bg-keep") == 0 && a + 1 < argc) {
			omsBgKeep = static_cast<float>(atof(argv[++a]));
		} else if (strcmp(argv[a], "--event-gain") == 0 && a + 1 < argc) {
			eventGain = static_cast<float>(atof(argv[++a]));
		} else if (strcmp(argv[a], "--oms-tau-mem") == 0 && a + 1 < argc) {
			omsTauMem = static_cast<float>(atof(argv[++a]));
		} else if (strcmp(argv[a], "--oms-center-size") == 0 && a + 1 < argc) {
			omsCenterSize = atoi(argv[++a]);
			omsCenterSizeSet = true;
		} else if (strcmp(argv[a], "--oms-center-sigma") == 0 && a + 1 < argc) {
			omsCenterSigma = static_cast<float>(atof(argv[++a]));
			omsCenterSigmaSet = true;
		} else if (strcmp(argv[a], "--oms-surround-size") == 0 && a + 1 < argc) {
			omsSurroundSize = atoi(argv[++a]);
			omsSurroundSizeSet = true;
		} else if (strcmp(argv[a], "--oms-surround-sigma") == 0 && a + 1 < argc) {
			omsSurroundSigma = static_cast<float>(atof(argv[++a]));
			omsSurroundSigmaSet = true;
		} else if (strcmp(argv[a], "--oms-mode") == 0 && a + 1 < argc) {
			const char* value = argv[++a];
			if (strcmp(value, "off") == 0) omsMode = MotionEnergy::OMS_OFF;
			else if (strcmp(value, "pre-gate") == 0) omsMode = MotionEnergy::OMS_PRE_GATE;
			else if (strcmp(value, "mask-only") == 0) omsMode = MotionEnergy::OMS_MASK_ONLY;
			else {
				fprintf(stderr, "Invalid --oms-mode '%s' (expected off, pre-gate, or mask-only)\n", value);
				return 2;
			}
		} else if (strcmp(argv[a], "--oms-mask-out") == 0 && a + 1 < argc) {
			omsMaskOut = argv[++a];
		} else if ((strcmp(argv[a], "--oms-k2") == 0 ||
		            strcmp(argv[a], "--oms-k3") == 0 ||
		            strcmp(argv[a], "--oms-k4") == 0) && a + 5 < argc) {
			fprintf(stderr, "%s is not supported by the single-scale Speck sOMS implementation\n", argv[a]);
			return 2;
		} else if (strcmp(argv[a], "--oms-debug-prefix") == 0 && a + 1 < argc) {
			omsDebug = true;
			omsDebugPrefix = argv[++a];
		} else if (strcmp(argv[a], "--oms-debug-interval") == 0 && a + 1 < argc) {
			omsDebugInterval = atoi(argv[++a]);
		} else if (strcmp(argv[a], "--spike-out") == 0 && a + 1 < argc) {
			spikeOutput = argv[++a];
		} else if (strcmp(argv[a], "--dat") == 0 && a + 1 < argc) {
			datPath = argv[++a];
		} else if (argv[a][0] != '-') {
			datPath = argv[a];
		}
	}

	for (int scale = 0; scale < 3; scale++) {
		if (omsCenterSizeSet) omsScales[scale].centerSize = omsCenterSize;
		if (omsCenterSigmaSet) omsScales[scale].centerSigma = omsCenterSigma;
		if (omsSurroundSizeSet) omsScales[scale].surroundSize = omsSurroundSize;
		if (omsSurroundSigmaSet) omsScales[scale].surroundSigma = omsSurroundSigma;
		if (omsThresholdSet) omsScales[scale].threshold = omsThreshold;
		const OmsScaleConfig& cfg = omsScales[scale];
		if (cfg.centerSize <= 0 || cfg.centerSize > 121 ||
		    cfg.surroundSize <= 0 || cfg.surroundSize > 121 ||
		    cfg.centerSize != cfg.surroundSize ||
		    cfg.centerSigma <= 0.0f || cfg.surroundSigma <= 0.0f ||
		    cfg.threshold < 0.0f || cfg.threshold > 1.0f) {
			fprintf(stderr, "Invalid OMS scale %d configuration\n", scale + 2);
			return 2;
		}
	}
	if (omsTauMem <= 0.0f) {
		fprintf(stderr, "Invalid --oms-tau-mem %.6f\n", omsTauMem);
		return 2;
	}
	if (omsMaskOut && !eventMode) {
		fprintf(stderr, "--oms-mask-out requires --events input\n");
		return 2;
	}

	// ---- Load input ----
	EventInput eventInput;
	VisualStimulus* stim = nullptr;
	int inWidth = 0, inHeight = 0, inChannels = 1, inLength = 0;

	if (eventMode) {
		if (!eventInput.load(eventPath)) {
			fprintf(stderr, "Failed to load event input: %s\n", eventPath);
			return 1;
		}
		inWidth    = eventInput.getWidth();
		inHeight   = eventInput.getHeight();
		inChannels = eventInput.getChannels();
		inLength   = eventInput.getLength();
		frameDurMs = (int)eventInput.getFrameDurMs();
		printf("[main] EventInput mode: %dx%d %d frames\n",
		       inWidth, inHeight, inLength);
	} else {
		stim = new VisualStimulus(datPath);
		stim->print();
		inWidth    = stim->getWidth();
		inHeight   = stim->getHeight();
		inChannels = stim->getChannels();
		inLength   = stim->getLength();
	}

	CARLsim sim("me", onGPU ? GPU_MODE : CPU_MODE, USER);
	// Network topology is selected in v1mt_network_config.h.
#if V1MT_NETWORK_MODE
	// MT1CDS/MT1CDSinh network
	Grid3D gridV1(inWidth, inHeight, 28 * 3);
	Grid3D gridMT(inWidth, inHeight, numDir);
	Grid3D gridMTnorm(inWidth, inHeight, 1);

	int gV1 = sim.createSpikeGeneratorGroup("V1", gridV1, EXCITATORY_NEURON);

	int gMT1CDS = sim.createGroup("MT1CDS", gridMT, EXCITATORY_NEURON);
	sim.setNeuronParameters(gMT1CDS, 0.02f, 0.2f, -65.0f, 8.0f);
	float wt_V1_MT1 = synScale * 15;
	int v1toMTstd = 3;
	sim.connect(gV1, gMT1CDS,
	            new connectV1toMT(wt_V1_MT1, v1toMTstd, motionProj1, true),
	            SYN_FIXED);

	int gMT1CDSinh = sim.createGroup("MT1CDSinh", gridMT, INHIBITORY_NEURON);
	sim.setNeuronParameters(gMT1CDSinh, 0.02f, 0.2f, -65.0f, 8.0f);
	float wt_V1_MT1inh = synScale * 15;
	sim.connect(gV1, gMT1CDSinh,
	            new connectV1toMT(wt_V1_MT1inh, v1toMTstd, motionProj1, false),
	            SYN_FIXED);
	sim.connect(gMT1CDSinh, gMT1CDS, "one-to-one", RangeWeight(1.0), 1.0f);
#else
	// Gaussian V1 -> MT network
	Grid3D gridV1(inWidth, inHeight, 8);
	Grid3D gridMT(inWidth, inHeight, numDir);
	int gV1 = sim.createSpikeGeneratorGroup("V1", gridV1, EXCITATORY_NEURON);
	int gMT = sim.createGroup("MT", gridMT, EXCITATORY_NEURON);
	sim.setNeuronParameters(gMT, 0.02f, 0.2f, -65.0f, 8.0f);
	sim.connect(gV1, gMT, "gaussian", RangeWeight(0.08), 1.0f,
	            RangeDelay(1), RadiusRF(3, 3, 0));
#endif

	// Use COBA mode
	sim.setConductances(true);
	auto setupStart = Clock::now();
	sim.setupNetwork();
	auto setupEnd = Clock::now();
	printf("[timing] setupNetwork: %.3f ms\n", ms_since(setupStart, setupEnd));

	PoissonRate rateV1(gridV1.N, onGPU);

	// Spike monitor for the selected MT population.
#if V1MT_NETWORK_MODE
	sim.setSpikeMonitor(gMT1CDS, spikeOutput);
#else
	sim.setSpikeMonitor(gMT, spikeOutput);
#endif

	MotionEnergy me(inWidth, inHeight, inChannels);
	me.setOmsMode(omsMode);
	const OmsScaleConfig& omsCfg = omsScales[0];
	me.setOmsGaussianParams(omsCfg.centerSize, omsCfg.centerSigma,
		omsCfg.surroundSize, omsCfg.surroundSigma);
	me.setOmsThreshold(omsCfg.threshold);
	me.setOmsTauMem(omsTauMem);
	me.setOmsBackgroundKeep(omsBgKeep);
	me.setEventGain(eventGain);
	me.setOmsDebug(omsDebug, omsDebugInterval, omsDebugPrefix);
	const char* omsModeName = omsMode == MotionEnergy::OMS_OFF ? "off" :
		(omsMode == MotionEnergy::OMS_MASK_ONLY ? "mask-only" : "pre-gate");
	printf("[main] OMS mode=%s bgKeep=%.3f eventGain=%.3f maskOut=%s\n",
		omsModeName, omsBgKeep, eventGain, omsMaskOut ? omsMaskOut : "disabled");
	printf("[main] Speck sOMS center=%d/%.3f surround=%d/%.3f threshold=%.3f tau_mem=%.6f\n",
		omsCfg.centerSize, omsCfg.centerSigma,
		omsCfg.surroundSize, omsCfg.surroundSigma, omsCfg.threshold, omsTauMem);

	std::ofstream omsMaskStream;
	std::vector<unsigned char> omsMaskHost;
	if (omsMaskOut) {
		omsMaskStream.open(omsMaskOut, std::ios::out | std::ios::binary | std::ios::trunc);
		if (!omsMaskStream) {
			fprintf(stderr, "Cannot open OMS mask output: %s\n", omsMaskOut);
			return 1;
		}
		const char magic[8] = {'O','M','S','M','A','S','K','1'};
		const uint32_t header[4] = {
			static_cast<uint32_t>(inWidth), static_cast<uint32_t>(inHeight),
			static_cast<uint32_t>(inLength), static_cast<uint32_t>(frameDurMs)
		};
		omsMaskStream.write(magic, sizeof(magic));
		omsMaskStream.write(reinterpret_cast<const char*>(header), sizeof(header));
		omsMaskHost.resize(inWidth * inHeight);
	}
	// ---- Run loop ----
	double totalStatsMs = 0.0;
	double totalMeMs = 0.0;
	double totalSetRateMs = 0.0;
	double totalRunMs = 0.0;
	double totalFrameMs = 0.0;
	auto loopStart = Clock::now();
	for (int i = 0; i < inLength; i++) {
		auto frameStart = Clock::now();
		double statsMs = 0.0;
		double meMs = 0.0;
		double setRateMs = 0.0;
		double runMs = 0.0;

		if (eventMode) {
			auto statsStart = Clock::now();
			unsigned char* onFrame  = eventInput.getOnFrame(i);
			unsigned char* offFrame = eventInput.getOffFrame(i);

			int N = inWidth * inHeight;
			long onSum = 0; int onNnz = 0;
			long offSum = 0; int offNnz = 0;
			for (int j = 0; j < N; j++) {
				onSum  += onFrame[j];  onNnz  += (onFrame[j] != 0);
				offSum += offFrame[j]; offNnz += (offFrame[j] != 0);
			}
			printf("frame[%d] ON: mean=%.4f nnz=%.1f%%  OFF: mean=%.4f nnz=%.1f%%\n",
			       i,
			       (double)onSum / N, 100.0 * onNnz / N,
			       (double)offSum / N, 100.0 * offNnz / N);
			auto statsEnd = Clock::now();
			statsMs = ms_since(statsStart, statsEnd);

			auto meStart = Clock::now();
			me.calcV1complexEvents(onFrame, offFrame,
			                       onGPU ? rateV1.getRatePtrGPU()
			                             : rateV1.getRatePtrCPU(),
			                       speed, onGPU);
			if (omsMaskStream.is_open()) {
				me.copyOmsMask(omsMaskHost.data());
				omsMaskStream.write(reinterpret_cast<const char*>(omsMaskHost.data()),
					static_cast<std::streamsize>(omsMaskHost.size()));
				if (!omsMaskStream) {
					fprintf(stderr, "Failed while writing OMS mask frame %d to %s\n", i, omsMaskOut);
					return 1;
				}
			}
			auto meEnd = Clock::now();
			meMs = ms_since(meStart, meEnd);
		} else {
			auto statsStart = Clock::now();
			unsigned char* frame = stim->readFrameChar();
			int N = inWidth * inHeight * inChannels;
			long sum = 0; int nnz = 0;
			for (int j = 0; j < N; j++) {
				sum += frame[j]; nnz += (frame[j] != 0);
			}
			printf("frame[%d] mean=%f nnz=%f%%\n",
			       i, (double)sum / N, 100.0 * nnz / N);
			auto statsEnd = Clock::now();
			statsMs = ms_since(statsStart, statsEnd);

			auto meStart = Clock::now();
			me.calcV1complex(frame,
			                 onGPU ? rateV1.getRatePtrGPU()
			                       : rateV1.getRatePtrCPU(),
			                 speed, onGPU);
			auto meEnd = Clock::now();
			meMs = ms_since(meStart, meEnd);
		}

		auto setRateStart = Clock::now();
		sim.setSpikeRate(gV1, &rateV1);
		auto setRateEnd = Clock::now();
		setRateMs = ms_since(setRateStart, setRateEnd);

		auto runStart = Clock::now();
		sim.runNetwork(frameDurMs / 1000, frameDurMs % 1000);
		auto runEnd = Clock::now();
		runMs = ms_since(runStart, runEnd);

		auto frameEnd = Clock::now();
		double frameMs = ms_since(frameStart, frameEnd);

		totalStatsMs += statsMs;
		totalMeMs += meMs;
		totalSetRateMs += setRateMs;
		totalRunMs += runMs;
		totalFrameMs += frameMs;

		printf("[timing] frame[%d] stats=%.3f ms motion_energy=%.3f ms setSpikeRate=%.3f ms runNetwork=%.3f ms total=%.3f ms\n",
		       i, statsMs, meMs, setRateMs, runMs, frameMs);
	}
	auto loopEnd = Clock::now();
	double loopMs = ms_since(loopStart, loopEnd);
	if (inLength > 0) {
		printf("[timing] summary frames=%d stats=%.3f ms/frame motion_energy=%.3f ms/frame setSpikeRate=%.3f ms/frame runNetwork=%.3f ms/frame total=%.3f ms/frame wall=%.3f ms\n",
		       inLength,
		       totalStatsMs / inLength,
		       totalMeMs / inLength,
		       totalSetRateMs / inLength,
		       totalRunMs / inLength,
		       totalFrameMs / inLength,
		       loopMs);
	}

	if (stim) delete stim;
	return 0;
}
