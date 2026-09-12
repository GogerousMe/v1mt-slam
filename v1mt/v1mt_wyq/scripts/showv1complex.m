% Initialize the OAT                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         : add pS WWDE aths etc.
clc;clear all;
initOAT
addpath '/home/cccchuaaaa/git/CARLsim6/tools/offline_analysis_toolbox/'


binWinMs = 50;


%% 2.设置参数及spike文件
height          = 80;                                    %刺激是 nrX*nrY的
width           = 80;
frame_dur       = 50;                                   %ms,每一帧刺激的时间
scale_factor    = 1.8;                                     %原始图像与光流图像的比例，越大，图像越清晰
frame_length    = 84 ;
nsteak          =28;                             
pos_str         = '.png';

%% 读取脉冲文件
SR = SpikeReader('/home/cccchuaaaa/git/CARLsim6/projects/v1mt_wyq/results/spk_V1.dat');  %../results/spk_V1.dat
s = SR.readSpikes(binWinMs);     %读取脉冲文件
numFrames = size(s,1);
%  s = reshape(s, numFrames, ...
%      grid3D(1), grid3D(2), ...
%      grid3D(3));
%   
%  s= reshape(s,grid3D(2),[],numFrames);
%对神经元数量进行一个补齐的操作(若最后一些神经元至始至终都没有产生过脉冲，则需要进行补齐)
% if ~isequal(size(s),[size(s,1),height*width*28*3]),s(size(s,1),height*width*28*3) = 0;
s = ceil(s/frame_dur*1000);                              %计算 1s内的响应次数，即频率(HZ)，取整

%%
for k=1:84
    data =reshape(s(k,:),height,width*28,3);   ssssssssssssssssssss                                            
%     figure(1),
%     imagesc([data(:,1:width*7,1);data(:,width*7+1:width*14,1);data(:,width*14+1:width*21,1);data(:,width*21+1:width*28,1)]);
%     colorbar;
%     set(gca,'CLim',[0,100])
%     colormap('jet')
%     set(gca,'xtick',[],'xticklabel',[])
%     set(gca,'ytick',[],'yticklabel',[])
%     title(k)

%     figure(2),
%     imagesc([data(:,1:width*7,2);data(:,width*7+1:width*14,2);data(:,width*14+1:width*21,2);data(:,width*21+1:width*28,2)]);
%     colorbar;
%     set(gca,'CLim',[0,100])
%     colormap('jet')
%     set(gca,'xtick',[],'xticklabel',[])
%     set(gca,'ytick',[],'yticklabel',[])
%     title(k)
% 
    figure(3),
    imagesc([data(:,1:width*7,3);data(:,width*7+1:width*14,3);data(:,width*14+1:width*21,3);data(:,width*21+1:width*28,3)]);
    colorbar;
    set(gca,'CLim',[0,100])
    colormap('jet')
    set(gca,'xtick',[],'xticklabel',[])
    set(gca,'ytick',[],'yticklabel',[])
    title(k)

    
    pause(0.5)
end