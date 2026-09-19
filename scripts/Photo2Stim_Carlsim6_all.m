% 初始化
initOAT
close all; clc; clear all;

% 设置根目录
root_dir = 'D:/A-V1MT/0723test/Database_orin/Davis/JPEGImages/';  % 根目录 Davis

% 获取所有子文件夹名称（每个类）
class_folders = dir(root_dir);
class_folders = class_folders([class_folders.isdir]);  % 只保留文件夹
class_folders = class_folders(~ismember({class_folders.name}, {'.', '..'}));  % 去除 "." 和 ".." 文件夹

% 遍历每个子文件夹（每个类）
for i = 1:numel(class_folders)
    class_name = class_folders(i).name;  % 当前类的名称
    pic_file = fullfile(root_dir, class_name);  % 当前类的文件夹路径

    % 创建 PictureStim 对象
    pic = PictureStim();

    % 获取当前类文件夹中的所有 .jpg 文件
    image_files = dir(fullfile(pic_file, '*.jpg'));
    num_images = numel(image_files);  % 获取图片文件数量

    % 设置跳帧步长
    step = 1;

    % 初始化 selected_frames 数组
    selected_frames = [];

    % 动态调整 k 的最大值，替换掉原来的 81
    max_frame = num_images-1;  % 图片数量减 1 为最大帧数

    % 遍历每一帧
    for k = 0:step:max_frame  % 根据文件夹中的图像数量设置最大帧数
        % 使用 sprintf 确保路径和文件名格式正确
        frame = fullfile(pic_file, sprintf('%05d.jpg', k));  % 构造正确的文件路径
        if exist(frame, 'file')  % 确保文件存在
            pic.add(frame, 1);  % 添加图片
            pic.resize([108 108]);  % 调整图片大小
            selected_frames(end+1) = k;  % 记录选择的帧
        else
            warning('帧文件 %s 不存在，跳过', frame);
        end
    end

    % 获取总帧数
    num_frames = numel(selected_frames);

    % 创建输出所需目录（若不存在）
    output_base = 'D:/A-V1MT/0723test/V1MT_Input';
    datasname   = 'Davis';
    out_dat_dir = fullfile(output_base, 'dat', datasname);
    out_avi_dir = fullfile(output_base, 'avi', datasname);
    out_log_dir = fullfile(output_base, 'log', datasname);
    if ~exist(out_dat_dir, 'dir'), mkdir(out_dat_dir); end
    if ~exist(out_avi_dir, 'dir'), mkdir(out_avi_dir); end
    if ~exist(out_log_dir, 'dir'), mkdir(out_log_dir); end

    % 构造输出文件名
    base_name = sprintf('Davis_%s_108x108x%d', class_name, num_frames);
    pic_stim = fullfile(out_dat_dir, [base_name '.dat']);
    avi_output = fullfile(out_avi_dir, [base_name '.avi']);
    frame_txt_path = fullfile(out_log_dir, [base_name '.txt']);

    % 图像处理
    pic.rgb2gray();

%     pic.plot;

    pic.save(pic_stim);
%     pic.record(avi_output);

    % 保存帧编号到 .txt 文件
    fid = fopen(frame_txt_path, 'w');
    if fid == -1
        error('无法打开文件 %s 进行写入。', frame_txt_path);
    end
    fprintf(fid, 'Selected Frame Count: %d\n', num_frames);
    fprintf(fid, 'Selected Frames:\n');
    fprintf(fid, '%d ', selected_frames);  % 一行输出
    fprintf(fid, '\n');
    fclose(fid);

    % 输出信息
    fprintf('%s 类别已成功生成\n', class_name);

end
