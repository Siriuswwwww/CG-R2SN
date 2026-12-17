function R2SNBuilder(mri_path, atlas_path, output_path, wi)
    % mri_paths_file: 包含MRI图像路径的txt文件路径
    % atlas_path: 固定的Atlas文件路径
    % output_path: 输出目录路径, 推荐使用xx/dataset_name的形式，便于管理
    % wi: 特征选择权重向量 (1表示选择该特征，0表示忽略)

    % 创建必要的子目录
    radiomics_dir = fullfile(output_path, 'radiomics');
    if ~isdir(radiomics_dir)
        mkdir(radiomics_dir);
    end
    
    r2sn_dir = fullfile(output_path, 'R2SN');
    if ~isdir(r2sn_dir)
        mkdir(r2sn_dir);
    end

    % 错误日志文件路径
    error_log_file = fullfile(output_path, 'error_log.txt');
    
    [~, name, ~] = fileparts(mri_path);
    if isempty(name)
        [~, name, ~] = fileparts(fullfile(mri_path));
    end
    
    try
        % 提取该MRI-Atlas对的特征
        features = extractRadiomicsFromAtlas(mri_path, atlas_path);
        
        % 保存结果到CSV文件
        output_csv = fullfile(radiomics_dir, [name, '.csv']);
        writetable(features, output_csv);
        
        fprintf('Successfully extracted Radiomics features and saved at: %s\n', output_csv);

        % 计算R2SN
        R2SN = constructR2SN(features, wi);
        
        % 保存R2SN结果到CSV文件
        output_r2sn_csv = fullfile(r2sn_dir, [name, '.csv']);
        writematrix(R2SN, output_r2sn_csv, 'Delimiter', 'comma');
        
        fprintf('Successfully construct R2SN and saved at: %s\n', output_r2sn_csv);
    catch ME
        % 使用fprintf输出错误信息
        fprintf('Failed to process MRI file: %s. Error: %s\n', mri_path, ME.message);
        
        % 记录错误信息到error_log.txt
        fid = fopen(error_log_file, 'a'); % 'a' 表示追加模式
        if fid == -1
            error('Unable to open error log file for writing.');
        end
        fprintf(fid, 'Failed to process MRI file: %s. Error: %s\n', mri_path, ME.message);
        fclose(fid);
    end

end