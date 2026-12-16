%% Export the Colab validation cases (see validation_cases.m)
% Writes output/colab_validation/export/{samples,geometry,refmedia}. Upload that
% "export" folder to Google Drive and run colab_validation.ipynb.
here = fileparts(mfilename('fullpath')); code_dir = fileparts(here);
addpath(code_dir, here);
V = validation_cases();
exp_dir = fullfile(fileparts(V(1).cfg.out_file), 'export');
for k = 1:numel(V)
    cfg = V(k).cfg; cfg.colab_export = exp_dir; cfg.make_figure = false;
    txt = run_sim_isolated(cfg);
    g = regexp(txt, 'Grid[^\n]*', 'match', 'once');
    fprintf('%-12s %s\n', V(k).name, g);
end
d = dir(fullfile(exp_dir, '**', '*.mat'));
fprintf('Export folder: %s (%d files, %.1f MB)\n', exp_dir, numel(d), sum([d.bytes])/1e6);
