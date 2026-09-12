%第一步：初始化并设置相应参数
%%1.1 初始化
clear;clc;close all;
addpath '/home/cccchuaaaa/git/CARLsim6/tools/offline_analysis_toolbox/'                  % readSpikes.m
% addpath './scripts/v1MTLIP/';                  % Conver8CompToVerticalAndHorizon.m

%%1.2 设置参数及spike文件路径
height          = 80;                                    %刺激是 nrX*nrY的
width           = 80;
frame           = 80;
frame_real      = 80;
frame_dur       = 50;                                    %ms,每一帧刺激的时间
scale_factor    = 1;                                     %原始图像与光流图像的比例，越大，图像越清晰
nrDir           = 8;                                     %MT响应是nrX*nrY*nrDir
threshold_ratio = 0.6;

input_file      = './input/daria_walk_80x80x84.dat';
spike_file      = './v1mt_results/daria_walk/80x80/spkMT1PDS.dat';


%%第二步：读取输入刺激文件和输出脉冲文件
% 2.1 读取已经变为stim的输入文件
fid = fopen(input_file);
vid = reshape(fread(fid),3,[]);
fclose(fid);
input_data   = reshape(vid(1,:),width,height,[]);

%2.2 读取输出脉冲文件
s = readSpikes(spike_file,frame_dur);                    %读取脉冲文件
%对神经元数量进行一个补齐的操作(若最后一些神经元至始至终都没有产生过脉冲，则需要进行补齐)
if ~isequal(size(s),[size(s,1),height*width*nrDir]),s(size(s,1),height*width*nrDir) = 0;end
s = ceil(s/frame_dur*1000);                              %计算 1s内的响应次数，即频率(HZ)，取整


%第三步：循环中调用函数 画框
for k = 1:1:30
    %%读取每一帧的数据，并调整为与图像相对应的数组
    data =reshape(s(k,:),height,width,8);  %%data为height,width,8大小的数组

    %%调用findBoundingBox函数，返回边界坐标值
    [min_x, max_x, min_y, max_y] = findBoundingBox(data,threshold_ratio);

    %%在对应的视频帧上画框
    
    %画视频帧
    h1 = subplot(2,1,1);
    imshow(input_data(:,:,k)/255);
    hold on
    axis equal;
    colormap(h1,'gray')
    ylabel(['t=[',num2str((k-1)*frame_dur),',',num2str(k*frame_dur),')ms'],'FontName','Times New Roman','FontSize',15,'Interpreter','latex')
    
    % 如果找到了放电神经元（即返回的最小最大值不是NaN）
    if ~isnan(min_x) && ~isnan(max_x) && ~isnan(min_y) && ~isnan(max_y)
    % 绘制矩形框
        rectangle('Position', [min_x, min_y, max_x - min_x, max_y - min_y], ...
              'EdgeColor', 'r', 'LineWidth', 2);  % 红色框，线宽2
    
        title('Bounding Box around Discharged Neurons');
        hold off;
    else
        disp('No discharged neurons found, no bounding box to draw.');
    end

    %绘制热度图
    h2 = subplot(2,1,2);
    imagesc(reshape(s(k,:),height,width*8));
    axis equal;
    axis([0 height*8 0 height])
    colormap(h2,'jet')
    colorbar;
    set(gca,'CLim',[0,100])%%设置热度图长度
    set(gca,'xtick',[],'xticklabel',[])
    set(gca,'ytick',[],'yticklabel',[])
    set(gca,'XTick',height/2:height:8*height);
    set(gca,'XTickLabel',{'→','↗','↑','↖','←','↙','↓','↘'});
    pause(1/10)
  
               
end








