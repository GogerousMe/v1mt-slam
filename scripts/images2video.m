%% 配置参数
folderPath = 'D:\A_Gorger\program\visual-wheel-imu-PJ\temp\clips\dev_first1000_mask_overlay\panel\'; % 图片所在文件夹路径
outputVideoName = 'M0_dev_first1000_mask_overlay_panel.mp4'; % 输出的视频文件名
fps = 5; % 视频帧率

%% 1. 获取并排序图片文件
% 获取文件夹下所有的 jpg 图片
imageFiles = dir(fullfile(folderPath, '*.png'));

% 【关键】按自然顺序排序，避免 1, 10, 11, 2... 的字典序错误
% 如果你的 MATLAB 版本较新，可以使用 natsortfiles；如果报错，可注释掉这行
try
    imageFiles = natsortfiles(imageFiles);
catch
    % 如果找不到 natsortfiles 函数，按修改时间排序作为备选
    [~, sortIdx] = sort([imageFiles.datenum]);
    imageFiles = imageFiles(sortIdx);
end

numFrames = length(imageFiles);
if numFrames == 0
    error('在指定文件夹下未找到任何 JPG 图片，请检查路径！');
end

%% 2. 初始化视频写入器 (MPEG-4 格式)
writerObj = VideoWriter(outputVideoName, 'MPEG-4');
writerObj.FrameRate = fps;
open(writerObj);

%% 3. 逐帧读取并写入视频
% 获取第一张图片的尺寸作为基准尺寸
firstFrame = imread(fullfile(folderPath, imageFiles(1).name));
baseHeight = size(firstFrame, 1);
baseWidth = size(firstFrame, 2);

fprintf('开始合成视频，共 %d 帧...\n', numFrames);
for i = 1:numFrames
    % 读取当前图片
    img = imread(fullfile(folderPath, imageFiles(i).name));

    % 【关键】校验并统一图片尺寸，防止因尺寸不一致导致程序崩溃
    if size(img, 1) ~= baseHeight || size(img, 2) ~= baseWidth
        warning('第 %d 张图片尺寸不一致，已自动缩放！', i);
        img = imresize(img, [baseHeight, baseWidth]);
    end

    % 写入视频
    writeVideo(writerObj, img);

    % 打印进度
    if mod(i, 100) == 0 || i == numFrames
        fprintf('进度: %d / %d (%.1f%%)\n', i, numFrames, (i/numFrames)*100);
    end
end

%% 4. 关闭视频写入器
close(writerObj);
fprintf('视频合成完毕！文件已保存为: %s\n', outputVideoName);