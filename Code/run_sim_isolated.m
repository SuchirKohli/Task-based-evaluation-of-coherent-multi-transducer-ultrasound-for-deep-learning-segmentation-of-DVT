function txt = run_sim_isolated(cfg) %#ok<INUSD> cfg is read by the script
%RUN_SIM_ISOLATED  Run simulate_comtus_dvt_v5.m with cfg in a private workspace.
%   txt = run_sim_isolated(cfg) returns the script's printed output. The script
%   uses names like k, p and a and calls close all, so loops that call it must
%   not share its workspace.
txt = evalc('run(fullfile(fileparts(mfilename(''fullpath'')), ''simulate_comtus_dvt_v5.m''))');
end
