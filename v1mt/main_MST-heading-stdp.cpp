#pragma GCC diagnostic error "-std=c++11" 
#include "PTI.h"
#include <carlsim.h>
#include <stdio.h>
#include <vector>
#include <iostream>
#include <fstream>
#include <ctime>
#include <string>
#include "util.h"
#include "helper.h"
#include "test.h"
using namespace std;

class MSTHeadingExperiment : public Experiment {
	private:
		const float COND_tAMPA  = 5.0, COND_tNMDA = 150.0, COND_tGABAa = 6.0, COND_tGABAb = 150.0;
		const float REG_IZH[4]  = { 0.02f, 0.2f, -65.0f, 8.0f };//RS神经元参数a,b,c,d
		const float FAST_IZH[4] = { 0.1f, 0.2f, -65.0f, 2.0f };//FS神经元参数a,b,c,d
		const LoggerMode verbosity;
		const SimMode simMode;
		string data_dir_root    = "./input_data/";
		string result_dir_root  = "./results/";
		string dataFile         = "digit_dir1xsame500_1000.csv";//784*7000;
		string MTDataFile       = (data_dir_root + dataFile);
		// naming for monitors
		string spk_name_prefix  = "spk_MST_";
		string conn_name_prefix = "conn_MT_MST_";
		string name_suffix      = ".dat";
		string sim_name         = "./results/sim_MST.dat";

	public:
		MSTHeadingExperiment(const SimMode simMode, const LoggerMode verbosity): simMode(simMode), verbosity(verbosity) {}

		void run(const ParameterInstances &parameters, std::ostream &outputStream) const {
			bool writeRes = true;
			int numIndi   = parameters.getNumInstances();    // number of network individuals 网络的个数
			if (numIndi > 1) 
				writeRes  = true;
			bool loadSimulation = false;//false
			float alpha;                                     // homeostatic（稳态） scaling factor
			float T;                                         // homeostatic time constant（常数）

			// MT group dimensions 
			int gridDim         = 28; // dimension of flow fields
			int nNeuronPerPixel = 1;
			Grid3D MTDim(gridDim, gridDim, nNeuronPerPixel); //15 x 15 x 40
			int nMT = gridDim * gridDim * nNeuronPerPixel;   // 

			// MST group dimensions 
			int nMSTDim = 4; 
			Grid3D MSTDim(nMSTDim, nMSTDim, 1);              // 8 x 8 x 1
			int nMST = nMSTDim * nMSTDim;                    // 64

			// Inh group dimensions 
			Grid3D inhDim(nMSTDim, nMSTDim, 1);              //8 x 8 x 1
			int nInh = nMST;                                 //64

			// neuron groups  用于保存神经元的组ID
			int gMT;
			int gMST[numIndi];
			int gInh[numIndi];
			int gMTR[numIndi];

			// inter-group connections 用于保存神经元间的链接组ID
			short int mtToMst[numIndi];
			short int mstToInh[numIndi];
			short int inhToMst[numIndi];

			// network run time
			int runTimeSec = 0;   //seconds
			int runTimeMs  = 500; //millisecond

			float poissBaseRate = 20.0f;//20 //50
			float targetMaxFR   = 250.0f;

			// training and testing parameters
			int totalSimTrial = 1500;
			int numTrial      = 1500;
			int numTrain      = 500;
			int numTest       = numTrial - numTrain;   //1280 - 1120 = 160
			int trial;
			int trainTrial;
			// arrays to store randomized test and train indices
			int trainTrials[numTrain];                //保存训练样本的ID
			int testTrials[numTest];	              //保存测试样本的ID

			float** MTData;                           // array to store input MT FR ;           
			float sortedMTArray[nMT];                 // vector to store sorted MT;     
			vector<float> poissRateVector;            // MT FR * 20.0f;                       

			//array to store sorted MT for all test trials
			float** testMTMatrix;                     //testMTMatrix = numTest x  nMT
			testMTMatrix = new float* [numTest];      //new float* [n]  返回一个动态数组，动态数组中保存的是float类型的指针
			for (int i = 0; i < numTest; i ++) 
			    testMTMatrix[i] = new float[nMT];

			// array to store reconstructed MT
			float*** recMTAll;                       //recMTAll=numIndi x numTest x nMT
			recMTAll = new float**[numIndi]; 
			for (int i = 0; i < numIndi; i ++) {
			    recMTAll[i] = new float*[numTest];    
			    for (int tr = 0; tr < numTest; tr ++)
					recMTAll[i][tr] = new float[nMT];
			}

			float** normRecMTAll;                   //normRecMTAll = numTest x nMT
			normRecMTAll = new float*[numTest]; 
			for (int i = 0; i < numTest; i ++)
				normRecMTAll[i] = new float[nMT];

			vector<vector<float> > sumNeurFR(numIndi, vector<float>(nMST, 0.0f)); //sumNeurFR = numIndi x nMST
			float maxFR; // FR threshold

			vector<vector<vector<float> > > weights(numIndi); // 3D vector to store connection weights for each individual
			vector<vector<float> > MSTSpikeRates(numIndi); // vector to store MST FR for each individual

			// 2D array to store correlation between input and reconstructed stimulis
			float** popCorrCoef;                   // popCorrCoef = numIndi x numTest
			popCorrCoef = new float*[numIndi];
			for (int i = 0; i < numIndi; i ++)
				popCorrCoef[i] = new float[numTest];

			// fitness scores for the two measurements
			float popFitness[numIndi];

			SpikeMonitor* SpikeMonMST[numIndi];
			ConnectionMonitor* CMMtToMst[numIndi];
			// Load MT response 
			MTData = loadData(MTDataFile, nMT, totalSimTrial); 

			// ---------------- CONFIG STATE ------------------- 
			CARLsim* const network = new CARLsim("MST-heading", simMode, verbosity);

			gMT = network->createSpikeGeneratorGroup("MT", MTDim, EXCITATORY_POISSON); //input
			for (unsigned int i = 0; i < numIndi; i++) {
				// creat neuron groups
				gMST[i] = network->createGroup("MST", MSTDim, EXCITATORY_NEURON,2);
				gInh[i] = network->createGroup("inh", inhDim, INHIBITORY_NEURON,2);

				network->setNeuronParameters(gMST[i], REG_IZH[0], REG_IZH[1] , REG_IZH[2] , REG_IZH[3]);
				network->setNeuronParameters(gInh[i],FAST_IZH[0], FAST_IZH[1], FAST_IZH[2], FAST_IZH[3]);
				network->setConductances(true, COND_tAMPA, COND_tNMDA, COND_tGABAa, COND_tGABAb);

				float gaussRadius = parameters.getParameter(i,17);
				//RangeWeight(min,init,max);
				mtToMst[i]  = network->connect(gMT  , gMST[i], "gaussian", RangeWeight(0.0f,parameters.getParameter(i,14), parameters.getParameter(i,14)), 1.0f, RangeDelay(1), RadiusRF(gaussRadius,gaussRadius,-1), SYN_PLASTIC);
				mstToInh[i] = network->connect(gMST[i], gInh[i], "random", RangeWeight(0.0f,parameters.getParameter(i,15), parameters.getParameter(i,15)), 0.1f, RangeDelay(1), -1, SYN_PLASTIC);
				inhToMst[i] = network->connect(gInh[i], gMST[i], "random", RangeWeight(0.0f,parameters.getParameter(i,16), parameters.getParameter(i,16)), 0.1f, RangeDelay(1), -1, SYN_PLASTIC);

				// set E-STDP to be STANDARD (without neuromodulatory influence) with an EXP_CURVE type.
				network->setESTDP(gMT    , gMST[i], true, STANDARD, ExpCurve(parameters.getParameter(i,0), parameters.getParameter(i,6) , parameters.getParameter(i,3), parameters.getParameter(i,7)));
				network->setESTDP(gMST[i], gInh[i], true, STANDARD, ExpCurve(parameters.getParameter(i,1), parameters.getParameter(i,8) , parameters.getParameter(i,4), parameters.getParameter(i,9)));
				network->setISTDP(gInh[i], gMST[i], true, STANDARD, ExpCurve(parameters.getParameter(i,5), parameters.getParameter(i,10), parameters.getParameter(i,2), parameters.getParameter(i,11)));

				// set homeostasis
				alpha = parameters.getParameter(i,18);
				T = 10;

				network->setHomeostasis(gMST[i], true, alpha, T); 
				network->setHomeostasis(gInh[i], true, alpha, T);
				network->setHomeoBaseFiringRate(gMST[i], parameters.getParameter(i,12), 0);
				network->setHomeoBaseFiringRate(gInh[i], parameters.getParameter(i,13), 0);
			}

			// ---------------- SETUP STATE -------------------
			// network->setupNetwork();

			PoissonRate* const poissRate = new PoissonRate(nMT);

			if (loadSimulation) {
				FILE* fId = NULL;
				fId = fopen(sim_name.c_str(), "rb");
				network->loadSimulation(fId);
			} 
			network->setupNetwork();
			
			//network->saveSimulation("./results/initial_net.dat",true);//储存初始化网络结构	

			for (int i = 0; i < numIndi; i++) {
				/*
				   stringstream name_id_ss;
				   name_id_ss << i;
				   name_id = name_id_ss.str();
				   spk_monitor_name = (result_dir_root + spk_name_prefix + name_id + name_suffix);
				   */
				string spk_monitor_name = result_dir_root + spk_name_prefix + to_string(i) + name_suffix;
                 		SpikeMonMST[i] = network->setSpikeMonitor(gMST[i], writeRes ? spk_monitor_name : "NULL");//"NULL");//不以文件形式 保存mst的响应
                		SpikeMonMST[i]->setPersistentData(false);

				string conn_monitor_name = result_dir_root + conn_name_prefix + to_string(i) + name_suffix;       //    ./results/conn_MT_MST_{i}.dat 
				CMMtToMst[i] = network->setConnectionMonitor(gMT, gMST[i], writeRes ? conn_monitor_name : "NULL"); //writeRes =false,不保存链接的二进制文件
				/*
				   if (writeRes) {
				   CMMtToMst[i] = network->setConnectionMonitor(gMT, gMST[i], conn_monitor_name);
				   } else {
				   CMMtToMst[i] = network->setConnectionMonitor(gMT, gMST[i], "NULL");
				   }
				*/
				CMMtToMst[i]->setUpdateTimeIntervalSec(-1);
			}
			//network->saveSimulation("./results/initial_net1.dat",true);//储存初始化网络结构
			// ---------------- RUN STATE -------------------
			//对所有样本进行打乱，然后选取numTrain个样本作文训练样本，选取numTest作为测试样本
			//trainTrials中保存的是选取训练样本的id号，testTrials保存的是选取的测试样本的id号
			
			shuffleTrials1(totalSimTrial, numTrain, numTest, trainTrials, testTrials); //取消打乱样本，顺序样本进行训练和测试
			
	 		// file to store train  trial numbers
             		std::ofstream fileTrainTrial;
             		string trainTrialFileName = (result_dir_root + "trainTrials.csv");//保存测试的样本号
             		fileTrainTrial.open(trainTrialFileName.c_str(), std::ofstream::out | std::ofstream::app);
		
			if (!loadSimulation) {
				/*** TRAINING - run network with MT activities on training trials ***/
				//一次选取训练样本输入网络
				for (unsigned int tr = 0; tr < numTrain; tr++) {
					trainTrial = trainTrials[tr];
			        //train trials
					fileTrainTrial << trainTrial << ",";
					// set spike rates for the input group
					for (unsigned int neur = 0; neur < nMT; neur ++){
						if(MTData[neur][trainTrial]!= 0)
  							poissRateVector.push_back(MTData[neur][trainTrial]*poissBaseRate);
						else
							poissRateVector.push_back(MTData[neur][trainTrial]*0);}
 							//将有数值的图像值设置放电率，允许放电。无数值的设置为不放电
						//poissRateVector.push_back(MTData[neur][trainTrial]*poissBaseRate); //所有的发射频率为0-20HZ;
					poissRate->setRates(poissRateVector);        //将vector中保存的频率绑定到poissRate对象，进而绑定到神经元组
					poissRateVector.clear();
					network->setSpikeRate(gMT, poissRate);
                                       
					

					// run network with stimulus
					network->runNetwork(runTimeSec, runTimeMs);//运行500ms

					if (writeRes && (tr % 10 == 0) ) {
						//若要记录权重，则每运行10个样本，记录一次
						for (unsigned int i = 0; i < numIndi; i++)
							weights[i] = CMMtToMst[i]->takeSnapshot();	
					}
					// run network for same amount of time with no stimulus，空转500ms
					poissRate->setRates(0.0f);
					network->setSpikeRate(gMT, poissRate);
					network->runNetwork(runTimeSec, runTimeMs);
				
			//	fileTrainTrial.close();
				}
					fileTrainTrial << endl;//换行
				//network->saveSimulation("./results/train_net.dat",true);
			}
			//network->saveSimulation("./results/train_net.dat",true);
			/******************* TESTING ***********************/ 
			network->startTesting(); //此功能可用于暂时禁用网络中的所有权重更新。turn off STDP-H

			std::ofstream fileFitness; 
			string fitFileName = (result_dir_root + "fitness.txt"); //从内存到硬盘,为输出(写)而打开文件,所有输出附加在文件末尾
			fileFitness.open(fitFileName.c_str(), std::ofstream::out | std::ofstream::app); 

			// file to store trial numbers
			std::ofstream fileTrial; 
			string trialFileName = (result_dir_root + "trials.csv");//保存测试的样本号
			fileTrial.open(trialFileName.c_str(), std::ofstream::out | std::ofstream::app);

			std::ofstream fileMST; 
			std::ofstream fileWts; 

			if (writeRes) {
				string mstFileName = (result_dir_root + "MST-fr.csv");
				fileMST.open(mstFileName.c_str(), std::ofstream::out | std::ofstream::app); 

				string wtsFileName = (result_dir_root + "weights.csv");
				fileWts.open(wtsFileName.c_str(), std::ofstream::out | std::ofstream::app);
			}

			// MT test data：160
			for (unsigned int tr = 0; tr < numTest; tr++) {
				trial = testTrials[tr];
				fileTrial << trial << ",";
				//将样本的数据读取到testMTMatrix中，testMTMatrix[i][j]表示i号样本的第j个数据
				for (unsigned int neur = 0; neur < nMT; neur ++) 
					testMTMatrix[tr][neur] = MTData[neur][trial];
			}	
			fileTrial << endl;//换行

			//记录每个网络的权重
			for (unsigned int i = 0; i < numIndi; i++) {
				weights[i] = CMMtToMst[i]->takeSnapshot();//记录每个网络的权重	
				if (writeRes) {//保存到weights.csv文件中
					for (unsigned int m = 0; m < nMST; m ++)
						for (unsigned int n = 0; n < nMT; n ++)
							fileWts << weights[i][m][n] << ",";
							fileWts << endl;
				}
			}
		//network->saveSimulation("./results/train1_net.dat",true);
			//运行网络500ms，空转500ms，重构输入
			for (unsigned int tr = 0; tr < numTest; tr++) {
				// set spike rates for the input group
				for (unsigned int neur = 0; neur < nMT; neur ++){
					if(testMTMatrix[tr][neur]!= 0)
  							poissRateVector.push_back(testMTMatrix[tr][neur]*poissBaseRate);
						else
							poissRateVector.push_back(testMTMatrix[tr][neur]*0);}
					//poissRateVector.push_back(testMTMatrix[tr][neur]*poissBaseRate);
				poissRate->setRates(poissRateVector);
				poissRateVector.clear();					
				network->setSpikeRate(gMT, poissRate);

				// run network with stimulus and record MST activity
				for (unsigned int i = 0; i < numIndi; i++) 
					SpikeMonMST[i]->startRecording();//启动脉冲记录
				network->runNetwork(runTimeSec, runTimeMs);
				for (unsigned int i = 0; i < numIndi; i++) {
					SpikeMonMST[i]->stopRecording();//关闭脉冲记录
					MSTSpikeRates[i] = SpikeMonMST[i]->getAllFiringRates();	//此函数返回组中每个神经元的放电率。获取当前测试样本时，MST的平均放电率

					// summing FR of each MST neuron across trials (calculate mean firing rates at the end)
					for (unsigned int neur = 0; neur < nMST; neur ++) {
						sumNeurFR[i][neur] += MSTSpikeRates[i][neur];
						if (writeRes) fileMST << MSTSpikeRates[i][neur] << ",";
					}
					// reconstruct input by taking the dot product of W and MST
					reconstructMT(weights[i], MSTSpikeRates[i], recMTAll[i][tr]);//重构输入	
					MSTSpikeRates[i].clear();
				}
				if (writeRes) fileMST << endl; //换行

				// run network for same amount of time with no stimulus，空转
				poissRate->setRates(0.0f);
				network->setSpikeRate(gMT, poissRate);
				network->runNetwork(runTimeSec, runTimeMs);
				//network->saveSimulation("./results/train2_net.dat",true);
			}
			//std::ofstream fileRecV; //tmp
			//fileRecV.open("./results/fileRecV.txt", std::ofstream::out | std::ofstream::app);

			for (unsigned int i = 0; i < numIndi; i++) {
				//计算两个矩阵的相关性
				popFitness[i] = calcCorr(recMTAll[i], testMTMatrix, numTest, nMT);

				maxFR = 0.0f;
				for (unsigned int neur = 0; neur < nMST; neur ++) {
					// calculate the mean FR for each neuron across trials
					sumNeurFR[i][neur] /= numTest;
					// find the max mean FR in MST group
					if (sumNeurFR[i][neur] > maxFR)
						maxFR = sumNeurFR[i][neur];
				}
				// if max mean FR greater than target max FR, subtract max mean from target
				// add penalty to fitness
				if (maxFR > targetMaxFR)
					popFitness[i] -= ((maxFR - targetMaxFR) / 1000);
				fileFitness << "popFitness-" << i << ": " << popFitness[i] << endl;
				outputStream << popFitness[i] << endl; // send correlation between input and reconstructed stimulus to ECJ
			}
			network->stopTesting();
			fileFitness.close();
			fileTrial.close();
			fileTrainTrial.close();

			if (writeRes) {
				if (!loadSimulation) 
					network->saveSimulation(sim_name, true);
                       //通过设置与通过CARLsim:：saveSimulation存储网络相同数量的组、连接和神经元，然后调用CARLsim：：loadSimulation覆盖文件中所有相应的突触权重和延迟值，可以从文件中加载过去的CARLsim网络。
				fileMST.close();
				fileWts.close();
			}
			delete poissRate;
			delete network;
		}
};

int main(int argc, char* argv[]) {
	const SimMode simMode = CPU_MODE;
	const LoggerMode verbosity = SILENT;
	const MSTHeadingExperiment experiment(simMode, verbosity);
	const PTI pti(argc, argv, cout, cin);
	pti.runExperiment(experiment);

	return 0;
}

