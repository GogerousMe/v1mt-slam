% 假设s是已经读取的脉冲数据，维度是height*width*8
% s的维度：height x width x 8, 其中8表示8个方向
%第一步：设置相应参数

function [min_x, max_x, min_y, max_y] = findBoundingBox(s,r)
    % 函数说明：根据脉冲数据s（维度为height x width x 8），r表示比例系数用于筛选符合条件的神经元
    % 选择响应总和最大的方向，找到放电神经元的位置并返回
    % 最小和最大xy坐标。

    % 获取图像的尺寸
    [height, width, num_directions] = size(s);

    % 第一步：统计每个方向的响应总和
    response_sum = zeros(1, num_directions);  % 存储每个方向的总和

    % 循环累加每个方向的响应
    for d = 1:num_directions
        response_sum(d) = sum(s(:,:,d), 'all');  % 对每个方向的矩阵求和
    end

    % 第二步：选择响应总和最大的方向
    [~, max_direction] = max(response_sum);  % 找到最大响应的方向编号（1到8）

    % 第三步：提取最大响应方向对应的矩阵
    direction = s(:,:,max_direction);  % 获取对应方向的矩阵，维度是height x width

    % 第四步：找到放电神经元的位置
    % % 1.1假设放电是指值非零
    discharged_neurons = direction ~= 0;  % 找到所有放电神经元，逻辑矩阵（值非零）
    %1.2 设定阈值 （先找到放电响应最大的位置，确定锚框范围）

%      % 第四步：找到最大响应强度fmax及其对应的神经元位置
%     fmax = max(direction(:));  % 找到最大响应强度fmax
%     % [fmax_row, fmax_col] = find(direction == fmax);  % 找到fmax的神经元位置
% 
%     % 计算放电强度 >= fmax * r 的区域
%     threshold = fmax * r;
%     discharged_neurons = direction >= threshold;  % 找到强度大于等于fmax*r的神经元

    % 找到满足条件的放电神经元中最小和最大xy位置
    [rows, cols] = find(discharged_neurons);  % 获取所有放电神经元的位置

    % 如果存在放电神经元
    if ~isempty(rows)
        min_x = min(cols);  % 最小x位置
        max_x = max(cols);  % 最大x位置
        min_y = min(rows);  % 最小y位置
        max_y = max(rows);  % 最大y位置
    else
        % 如果没有放电神经元，返回NaN值
        min_x = NaN;
        max_x = NaN;
        min_y = NaN;
        max_y = NaN;
    end
end
