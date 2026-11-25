function cfg = dh_hdphmm_config(varargin)
%DH_HDPHMM_CONFIG Default HDP-HMM configuration (mirror of python HDPHMMConfig).
%   cfg = dh_hdphmm_config('K', 12, 'b0', 0.05, ...)
cfg = struct( ...
    'K', 12, ...            % weak-limit truncation level
    'alpha', 1.0, ...       % group concentration (initial value)
    'gamma', 1.0, ...       % top-level concentration (initial value)
    'm0', 0.0, 'k0', 0.01, 'a0', 2.0, 'b0', 0.1, ...   % NIG base measure (Gaussian emissions)
    'leaf', false, ...      % regression emission at the last node
    'r0', 0.0, 'l0', 1.0, 'c0', 2.0, 'd0', 1.0, ...    % NIG prior of the leaf regression
    'a_alpha', 1.0, 'b_alpha', 1.0, 'a_gamma', 1.0, 'b_gamma', 1.0, ...
    'resample_hyper', true);
for i = 1:2:numel(varargin)
    cfg.(varargin{i}) = varargin{i + 1};
end
end
