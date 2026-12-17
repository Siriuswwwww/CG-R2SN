function mri_paths = readMRIPaths(mri_paths_file)
    % 读取包含MRI路径的文件（支持txt和csv格式）
    [~,~,ext] = fileparts(mri_paths_file);
    
    if strcmpi(ext, '.txt')
        % 使用fopen和fgets读取txt文件的所有行
        fid = fopen(mri_paths_file, 'r');
        if fid == -1
            error('Unable to read file: %s', mri_paths_file);
        end
        mri_paths = {};
        tline = fgetl(fid);
        while ischar(tline)
            mri_paths{end+1} = tline;
            tline = fgetl(fid);
        end
        fclose(fid);
    elseif strcmpi(ext, '.csv')
        % 假设CSV文件的第一列是MRI路径
        table_data = readtable(mri_paths_file);
        mri_paths = table_data{:,1}; % 提取第一列数据作为MRI路径
    else
        error('Unsupported file types. Please provide a .txt or .csv file.');
    end
end