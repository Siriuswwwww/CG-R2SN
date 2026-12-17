
    current_dir = fileparts(mfilename('fullpath'));
    addpath(genpath(current_dir));
    %%% >>>>>>>>>>>>>>>>>>>>>>  main config <<<<<<<<<<<<<<<<<<<<<<<<< %%%
    output_path = 'example/local\organized_data\R2SN';
    mri_paths_file = 'example/local\organized_data\imglist.txt';
   
    
    numCores = 4;  %set parpool cores

    atlas_path = fullfile(current_dir, 'template', 'BN_Atlas_246_1mm.nii');
    feature_weighted = load(fullfile(current_dir, 'template', 'wi_90.mat'));
    feature_weighted = logical(feature_weighted.wi);
    %%% ============================================================ %%%
    
    % Turn off GLCM computing warnings
    warning('off', 'images:graycomatrix:scaledImageContainsNan');

    % Read MRI paths and filter out already processed files
    mri_paths_all = readMRIPaths(mri_paths_file);
    mri_paths_undone = mri_paths_all;

    if isempty(mri_paths_undone)
        disp('No files to process. Exiting script.');
        return; % Exit the script
    end
    
    if isempty(gcp('nocreate'))
        parpool(numCores);
    end

    % Use parfor for parallel execution
    for i = 1:length(mri_paths_undone)
        mri_path = mri_paths_undone{i};
        R2SNBuilder(mri_path, atlas_path, output_path, feature_weighted)
    end
    
    delete(gcp('nocreate'));