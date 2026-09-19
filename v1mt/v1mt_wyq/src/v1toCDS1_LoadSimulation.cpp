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
#include <motion_energy.h>
#include <visual_stimulus.h>

#include <vector>
#include <cassert>
#include <cstdio>
#include <iostream>
#include <cmath>
#include <stdlib.h>
#include <opencv2/opencv.hpp>
#include <fstream>
#include <string>



// #include <string>
// the dimension of the input stimulus
#define nrX (80)
#define nrY (80)
#define frameReal (82)
#define classname "1"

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

/*self*/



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

class connectV1toMT: public ConnectionGenerator {
public:
	connectV1toMT(float weightScale, int standDev, float (*proj)[8], bool usePosWts) { //构造函数 初始化类对象
		this->weightScale = weightScale;
		this->standDev = standDev;
		this->proj = proj;//二维数组作为参数传入的时候退化为指向首行的指针，同时必须指定列数，因为数组元素的地址计算需要列数作为偏移量，由于其在内存中是连续存储的，所以不能用float **proj(这只能访问不连续存储的指针数组)
		this->usePosWts = usePosWts;
	}
	//成员变量
	float weightScale;
	int standDev;
	float (*proj)[8];
	bool usePosWts;
	//成员函数
	void connect(CARLsim* sim, int srcGrp, int i, int destGrp, int j, float& weight, float& maxWt, float& delay, bool& connected)
	{

		if (usePosWts) {//逻辑参数，兴奋+抑制-
			// use only the positive weights in motionProj[]
			connected = connected && (proj[i][j]>0);//当且仅当前后位置一样且v1神经元所在28个方向中的一个对mt神经元所在的8个方向中的一个是正刺激的
			weight = proj[i][j]*weightScale;//[28][8]中的值乘上尺度系数
		}
		else {
			// use only the negative weights in motionProj[], note the -
			connected = connected && (proj[i][j]<0);
			weight = -proj[i][j]*weightScale;
		}

		// // pre (V1): get x,y coordinates, index of the space-time filter, and scale (0-2)
		// int v1X = i%nrX;
		// int v1Y = (i/nrX)%nrY;
		// int spaceTimeInd = (i/(nrX*nrY))%28;//
		// int scale = i/(nrX*nrY)/28;//

		// // post (MT): get x,y coordinates, direction (8 in 45deg increments)
		// int mtX = (j%nrX);
		// int mtY = ((j/nrX)%nrY);
		// int dir = j/(nrX*nrY);

		// The 1-D Gaussian filter is given by mtPoolFilt: It is pars.mtSpatialPoolingFilter in the S&H model, and
		// normpdf(-9:9,0,3) in Matlab. mtPoolFilt stores only the last 9 elements (starting at the peak). So if mtX
		// and v1X are i pixel away from each other, the Gaussian contribution factor is mtPoolFilt[i]. Apply in X and Y
		// to generate a 2-D Gaussian.
		// int gaussX = abs(round(mtX-v1X));//分别是MT和V1神经元之间在X轴和Y轴上的距离
		// int gaussY = abs(round(mtY-v1Y));
		// float gauss = ((gaussX<poolCDSsz)?poolCDSfilt[gaussX]:0.0f) * ((gaussY<poolCDSsz)?poolCDSfilt[gaussY]:0.0f);//计算高斯滤波值，只考虑较近的神经元
		// bool connectGauss = v1X==mtX && v1Y==mtY;//用于表示V1和MT神经元是否位于相同的坐标位置

		// if (usePosWts) {//逻辑参数，兴奋+抑制-
		// 	// use only the positive weights in motionProj[]
		// 	connected = connectGauss && (proj[spaceTimeInd][dir]>0);//当且仅当前后位置一样且v1神经元所在28个方向中的一个对mt神经元所在的8个方向中的一个是正刺激的
		// 	weight = proj[spaceTimeInd][dir]*weightScale;//[28][8]中的值乘上尺度系数
		// }
		// else {
		// 	// use only the negative weights in motionProj[], note the -
		// 	connected = connectGauss && (proj[spaceTimeInd][dir]<0);
		// 	weight = -proj[spaceTimeInd][dir]*weightScale;
		// }
	    //相同位置，兴奋AND连接权重为+才使得connected=1；抑制AND连接权重为-才使得connected=1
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
		int prePool = i/(nrX*nrY); // direction given by groups 0-7

		int postX = j%(nrX);
		int postY = (j/nrX)%(nrY);
		int postPool = j/(nrX*nrY);

		// fast_exp(x) is 1 at x=0, and decays such that at x=-1 it is 0
		float gaus = fast_exp(-((postX-preX)*(postX-preX)+(postY-preY)*(postY-preY))/(2*standDev*standDev));

		// either stayWithinPool: connect only if directions of pre and post are the same AND if gaussian
		// or !stayWithinPool: connect if gaussian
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
		// wrap around
		int preX     = i%nrXpre;
		int preY     = (i/nrXpre)%nrYpre;
		int prePool  = i/(nrXpre*nrYpre);

		int postX   = ((j%nrXpost)*nrXpre)/nrXpost;
		int postY   = (((j/nrYpost)%nrYpost)*nrYpre)/nrYpost;
		int postPool = j/(nrXpost*nrYpost);

		// if stayWithinPool is set: only connect if pre and post are in the same pool
		connected = preX==postX && preY==postY && (stayWithinPool && prePool==postPool || !stayWithinPool);
		weight = this->weight;
		delay = 1;
	}
};

// class PictureStim {
// public:
//     PictureStim(std::string folderPath, int totalFrames, int resizeW = 80, int resizeH = 80)
//         : folderPath(folderPath), totalFrames(totalFrames), currentFrameIndex(0),
//           targetWidth(resizeW), targetHeight(resizeH) {
//         height = width = channels = 0;
//         frameData = nullptr;
//     }

//     ~PictureStim() {
//         if (frameData) delete[] frameData;
//     }

//     void setResize(int w, int h) {
//         targetWidth = w;
//         targetHeight = h;
//     }

//     unsigned char* readFrameChar() {
//         if (frameData) delete[] frameData;
//         frameData = nullptr;

//         if (currentFrameIndex >= totalFrames) {
//             std::cerr << "所有帧已读取完毕。" << std::endl;
//             return nullptr;
//         }

//         char filename[200];
//         sprintf(filename, "%s/%05d.jpg", folderPath.c_str(), currentFrameIndex + 1);
//         cv::Mat img = cv::imread(filename, cv::IMREAD_COLOR);
//         if (img.empty()) {
//             std::cerr << "读取图像失败: " << filename << std::endl;
//             return nullptr;
//         }

//         // ✅ 使用用户设定的 targetWidth 和 targetHeight
//         cv::resize(img, img, cv::Size(targetWidth, targetHeight));

//         if (height == 0 || width == 0 || channels == 0) {
//             height = img.rows;
//             width = img.cols;
//             channels = img.channels();
//         }

//         frameData = new unsigned char[width * height * channels];
//         std::memcpy(frameData, img.data, width * height * channels * sizeof(unsigned char));

//         currentFrameIndex++;
//         return frameData;
//     }

//     int getWidth() const { return targetWidth; }
//     int getHeight() const { return targetHeight; }
//     int getChannels() const { return 1; }
// 	int getLength() const{return totalFrames;}


// private:
//     std::string folderPath;
//     int totalFrames;
//     int currentFrameIndex;

//     int height, width, channels;
//     int targetWidth, targetHeight; // 👈 新增目标尺寸参数
//     unsigned char* frameData;
// };
class PictureStim {
public:
    PictureStim(const std::string& folderPath, int totalFrames, int resizeW = 80, int resizeH = 80)
        : folderPath(folderPath), totalFrames(totalFrames), currentFrameIndex(0),
          targetWidth(resizeW), targetHeight(resizeH), frameData(nullptr) {}

    ~PictureStim() {
        if (frameData) delete[] frameData;
    }

    void setResize(int w, int h) {
        targetWidth = w;
        targetHeight = h;
    }

    int getWidth() const { return targetWidth; }
    int getHeight() const { return targetHeight; }
    int getChannels() const { return 1; } // always grayscale
    int getLength() const { return totalFrames; }

    // ✅ 主接口：与 VisualStimulus.readFrameChar() 一致
    unsigned char* readFrame() {
        if (frameData) {
            delete[] frameData;
            frameData = nullptr;
        }

        if (currentFrameIndex >= totalFrames) {
            std::cerr << "所有帧已读取完毕。" << std::endl;
            return nullptr;
        }

        // 构建文件路径
        char filename[256];
        sprintf(filename, "%s/in%05d.jpg", folderPath.c_str(), currentFrameIndex + 1);
        cv::Mat img = cv::imread(filename, cv::IMREAD_COLOR);
        if (img.empty()) {
            std::cerr << "图像读取失败: " << filename << std::endl;
            return nullptr;
        }

        // 1️上下翻转（flipud）
        // cv::flip(img, img, 0);

        // 2️转为灰度
        cv::Mat gray;
        cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);

        // 3️resize 到目标尺寸
        cv::resize(gray, gray, cv::Size(targetWidth, targetHeight));

        // 4️转为 float 归一化 [0,1]
        cv::Mat floatImg;
        gray.convertTo(floatImg, CV_32F, 1.0 / 255.0);

        // 5️再 scale 回 uchar 类型的 [0,255]
        cv::Mat normUchar;
        floatImg.convertTo(normUchar, CV_8U, 255.0);

        // 6️分配并复制数据（以 unsigned char* 返回）
        int dataSize = targetWidth * targetHeight; // 单通道
        frameData = new unsigned char[dataSize];
        std::memcpy(frameData, normUchar.data, dataSize);

        currentFrameIndex++;
        return frameData;
    }

private:
    std::string folderPath;
    int totalFrames;
    int currentFrameIndex;

    int targetWidth;
    int targetHeight;

    unsigned char* frameData;
};




int main(int argc, const char* argv[]) {
	// ---------------- CONFIG STATE -------------------
	bool onGPU     = true;
	int frameDurMs = 50;
	int numDir     = 8;
	double speed   = 1.5;
	float synScale = 0.1;
	// int frameReal = 38;

	std::string simulationNetworkPath = "v1toCDS1netwrok_" + std::to_string(nrX) + "x" + std::to_string(nrY) + ".dat";
	// printf("classname:%s\n",classname);

    FILE* fid      = fopen(simulationNetworkPath.c_str(),"rb");

	CARLsim sim("LoadSimulation", onGPU?GPU_MODE:CPU_MODE, USER);
	// Input stimulus created using the MATLAB script "createGratingVideo.m"
	// VisualStimulus stim("input/daria_jump32x32x67.dat");
	// VisualStimulus stim("input/grating.dat");
	// VisualStimulus stim("input/daria_walk_gray.dat"); daria_walk_80x80x84
	// VisualStimulus stim("input/daria_walk_80x80x84.dat");
	// VisualStimulus stim("input_OTB/Basketball_80x80.dat");
	// VisualStimulus stim("input/davis_lucia_mask_32x32x70.dat");
	// VisualStimulus stim("input/daria_walk_call_32x32x84.dat");
	// VisualStimulus stim("input/OTB_ALL_80x80x4899.dat");
	// VisualStimulus stim("input/davis_paragliding_32x32x70.dat");
    // VisualStimulus stim("input/snowboard_80x80x66.dat");
    // VisualStimulus stim("input/davis_lucia_80x80x65.dat");
	// VisualStimulus stim("input/otb100_david3_80x80x252.dat");
	// VisualStimulus stim("input/snowboard_32x32x65.dat");
	// VisualStimulus stim("input/davis_bear_80x80x82.dat");


	// PictureStim stim("/home/cccchuaaaa/git/picture_data_base//moive/walk/daria_walk/", 80);
	// stim.setResize(nrX, nrY); //


	// std::string stimPath = "input/0723/Davis_" classname  "_"+ std::to_string(nrX) + "x" + std::to_string(nrY) + "x" + std::to_string(frameReal) + ".dat";
	std::string stimPath = "input/grating_3speed_object.dat";
	std::cout << "stimPath:" << stimPath << std::endl;
	VisualStimulus stim(stimPath);
	// std::string spikeFile = "/home/cccchuaaaa/git/CARLsim6/projects/v1mt_wyq/results/dataProcessedTXT/spk_MT1CDS.txt";
	// VisualStimulus stim("input/highway_32x32x100.dat");


	// stim.print();

	// We want to create neuronal populations responding to `numDir` different
	// directions of motion at every pixel of the stimulus.
	Grid3D gridV1(stim.getWidth(), stim.getHeight(), 28*3);//8 numdir
	Grid3D gridMT(stim.getWidth(), stim.getHeight(), numDir);
	Grid3D gridMTnorm(stim.getWidth(), stim.getHeight(), 1);


	// Primary visual cortex (V1) neurons will receive input from the `MotionEnergy`
	// object. Filter responses of the `MotionEnergy` object will be converted to
	// mean firing rates of a Poisson process (using the `PoissonRate` object).
	int gV1=sim.createSpikeGeneratorGroup("V1", gridV1, EXCITATORY_NEURON);

	// MTCDS
	int gMT1CDS=sim.createGroup("MT1CDS", gridMT, EXCITATORY_NEURON);
	// int gMT2CDS=sim.createGroup("MT2CDS", gridMT, EXCITATORY_NEURON);
	// int gMT3CDS=sim.createGroup("MT3CDS", gridMT, EXCITATORY_NEURON);
	sim.setNeuronParameters(gMT1CDS, 0.02f, 0.2f, -65.0f, 8.0f);
	// sim.setNeuronParameters(gMT2CDS, 0.02f, 0.2f, -65.0f, 8.0f);
	// sim.setNeuronParameters(gMT3CDS, 0.02f, 0.2f, -65.0f, 8.0f);
	float wt_V1_MT1 = synScale*15;
	// float wt_V1_MT2 = synScale*8.0;
	// float wt_V1_MT3 = synScale*4.0;
	int v1toMTstd = 3; // g=normpdf(-3:3,0,0.75);g/trapz(-3:3,g)
	sim.connect(gV1, gMT1CDS, new connectV1toMT(wt_V1_MT1,v1toMTstd,motionProj1,true), SYN_FIXED);
	// sim.connect(gV1, gMT2CDS, new connectV1toMT(wt_V1_MT2,v1toMTstd,motionProj2,true), SYN_FIXED);
	// sim.connect(gV1, gMT3CDS, new connectV1toMT(wt_V1_MT3,v1toMTstd,motionProj3,true), SYN_FIXED);
	// sim.connect(gV1, gMT, "gaussian", RangeWeight(0.035), 1.0f, RangeDelay(1), RadiusRF(3,3,0));

	//CDSinh
	int gMT1CDSinh=sim.createGroup("MT1CDSinh", gridMT, INHIBITORY_NEURON);
	// int gMT2CDSinh=sim.createGroup("MT2CDSinh", gridMT, INHIBITORY_NEURON);
	// int gMT3CDSinh=sim.createGroup("MT3CDSinh", gridMT, INHIBITORY_NEURON);
	sim.setNeuronParameters(gMT1CDSinh, 0.02f, 0.2f, -65.0f, 8.0f);
	// sim.setNeuronParameters(gMT2CDSinh, 0.02f, 0.2f, -65.0f, 8.0f);
	// sim.setNeuronParameters(gMT3CDSinh, 0.02f, 0.2f, -65.0f, 8.0f);
	// (ii) negative weights
	float wt_V1_MT1inh = synScale*15;
	// float wt_V1_MT2inh = synScale*8.0;
	// float wt_V1_MT3inh = synScale*4.0;
	sim.connect(gV1, gMT1CDSinh, new connectV1toMT(wt_V1_MT1inh,v1toMTstd,motionProj1,false), SYN_FIXED);
	// sim.connect(gV1, gMT2CDSinh, new connectV1toMT(wt_V1_MT2inh,v1toMTstd,motionProj2,false), SYN_FIXED);
	// sim.connect(gV1, gMT3CDSinh, new connectV1toMT(wt_V1_MT3inh,v1toMTstd,motionProj3,false), SYN_FIXED);

	// // sim.connect(gV1, gMTinh, "gaussian", RangeWeight(0.035), 1.0f, RangeDelay(1), RadiusRF(3,3,0));
	sim.connect(gMT1CDSinh, gMT1CDS, "one-to-one", RangeWeight(1.0), 1.0f);
	// sim.connect(gMT2CDSinh, gMT2CDS, "one-to-one", RangeWeight(0.15), 1.0f);
	// sim.connect(gMT3CDSinh, gMT3CDS, "one-to-one", RangeWeight(0.15), 1.0f);


	// int gMTCDSnorm=sim.createGroup("MTnorm", gridMTnorm, INHIBITORY_NEURON);
	// sim.setNeuronParameters(gMTCDSnorm, 0.1f, 0.2f, -65.0f, 2.0f);

	// // sim.connect(gMT,gMTnorm,"gaussian",RangeWeight(0.0005), 1.0f, RangeDelay(1), RadiusRF(3,3,0));
	// // sim.connect(gMTnorm,gMT,"gaussian",RangeWeight(0.0005), 1.0f, RangeDelay(1), RadiusRF(3,3,0));
	// // MT normalization
	// // In the S&H model, neuron activity is normalized by the activity of ALL MT neurons. We normalize in a large
	// // Gaussian spatial neighborhood (wMTtoMTnormRadius) instead, but still take into account the activity of all
	// // 3 MT pools within that neighborhood.
	// float wt_MT_MTnorm = synScale*0.12;
	// int wMTtoMTnormRadius = 3;
	// bool stayWithinPool = false; // collapse 8 directions onto 1 pool
	// sim.connect(gMT1CDS, gMTCDSnorm, new connectGauss(wMTtoMTnormRadius,wt_MT_MTnorm,stayWithinPool),SYN_FIXED);
	// sim.connect(gMT2CDS, gMTCDSnorm, new connectGauss(wMTtoMTnormRadius,wt_MT_MTnorm,stayWithinPool),SYN_FIXED);
	// sim.connect(gMT3CDS, gMTCDSnorm, new connectGauss(wMTtoMTnormRadius,wt_MT_MTnorm,stayWithinPool),SYN_FIXED);
	// float wt_MTnorm_MT = -synScale*1;
	// stayWithinPool = false;
	// int MTdim[3]		= {nrX,nrY,8}; 		// goes for MT1, MT2, and MT3

	// int MTnormDim[3]	= {nrX,nrY,1};		// only 1 pool
	// sim.connect(gMTCDSnorm, gMT1CDS, new connectOneToOne(MTnormDim,MTdim,wt_MTnorm_MT,stayWithinPool),SYN_FIXED);
	// sim.connect(gMTCDSnorm, gMT2CDS, new connectOneToOne(MTnormDim,MTdim,wt_MTnorm_MT,stayWithinPool),SYN_FIXED);
	// sim.connect(gMTCDSnorm, gMT3CDS, new connectOneToOne(MTnormDim,MTdim,wt_MTnorm_MT,stayWithinPool),SYN_FIXED);

	// Use COBA mode
	sim.setConductances(true);
	// ---------------- SETUP STATE -------------------
    //加载已有的网络结构
    sim.loadSimulation(fid);
	sim.setupNetwork();
    fclose(fid);
	PoissonRate rateV1(gridV1.N, onGPU);


	// sim.setSpikeMonitor(gV1, "DEFAULT");
	sim.setSpikeMonitor(gMT1CDS, "DEFAULT");
	// sim.setSpikeMonitor(gMT2CDS, "DEFAULT");
	// sim.setSpikeMonitor(gMT3CDS, "DEFAULT");

	// The MotionEnergy object has to be initialized with the stimulus size.
	MotionEnergy me(stim.getWidth(), stim.getHeight(), stim.getChannels());
	unsigned char* frame;
	printf("channels:%d",stim.getChannels());

	// unsigned char* frame;
	// // ---------------- RUN STATE -------------------
	for (int i=0; i<stim.getLength(); i++) {
		// Repeated calls to this function will ready one frame at a time from the
		// stimulus file, automatically advancing to the next frame.
		frame = stim.readFrameChar();
		// The `MotionEnergy` object has a bunch of intermediate steps that could be
		// accessed, such as the V1 linear filter response (excluding normalization, etc.).
		// Here we want to convert a `frame` of the stimulus to V1 complex cell responses,
		// and use them to fill up the `rateV1` container. Thus we have to pass the right
		// PoissonRate pointer (could live either on the host or the device).
		// Since the `MotionEnergy` object does all calculations on the GPU, passing the
		// `onGPU` flag will avoid copying all data from GPU to CPU, only to copy it back
		// to a PoissonRate container on the GPU.
		me.calcV1complex(frame, onGPU?rateV1.getRatePtrGPU():rateV1.getRatePtrCPU(),speed, onGPU);
		sim.setSpikeRate(gV1, &rateV1);

		sim.runNetwork(frameDurMs/1000, frameDurMs%1000);
	}
// 	for (int i = 0; i < stim.getLength(); i++) {
//     	unsigned char* frame = stim.readFrame();
//    		if (!frame) break;

//    		me.calcV1complex(frame,onGPU ? rateV1.getRatePtrGPU() : rateV1.getRatePtrCPU(),speed,onGPU);
// 		sim.setSpikeRate(gV1, &rateV1);

//     	sim.runNetwork(frameDurMs / 1000, frameDurMs % 1000);
// }


	return 0;
}
