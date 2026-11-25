function [bands, gains, shapes] = dh_predict_details(X, h, ism, Y_true)
%DH_PREDICT_DETAILS Level-0 detail sub-bands {LH0, HL0, HH0} of the HR image.
%   Trans-band shapes T of the LR level-1 sub-bands, gains G from the
%   inter-scale HDP-HMM (Bayesian model averaging over the kept samples):
%       W0_hat(child) = G(parent) * T(child).
cfg = ism.cfg;
names = {'LH', 'HL', 'HH'};
dec = dh_wavedec2(X, h, 3, cfg.mode);
bands = cell(1, 3); gains = cell(1, 3); shapes = cell(1, 3);
if strcmp(cfg.gain_model, 'none')
    for o = 1:3, bands{o} = zeros(size(X)); end
    return;
end
if strcmp(cfg.gain_model, 'oracle')
    [bands{1}, bands{2}, bands{3}] = dh_residual_details(X, Y_true, h, cfg.mode);
    return;
end
for o = 1:3
    T = dh_transband(dec.details{1}{o}, names{o}, cfg.transband_mode, cfg.alignment);
    om = ism.(names{o});
    [n1, m1] = size(dec.details{1}{o});
    if strcmp(cfg.gain_model, 'edge')
        G = cfg.edge_gain * ones(n1, m1);
    elseif strcmp(cfg.gain_model, 'constant') || isempty(om.samples)
        G = om.constant_gain * ones(n1, m1);
    else
        Ys = (dh_chain_observations(dec, o) - om.mean) ./ om.std;
        g = zeros(size(Ys, 1), 1);
        for i = 1:numel(om.samples)
            g = g + dh_forward_gain(om.samples{i}, Ys);
        end
        G = reshape(g / numel(om.samples), m1, n1).';    % row-major chains -> n1 x m1
    end
    bands{o} = kron(G, ones(2)) .* T;
    gains{o} = G;
    shapes{o} = T;
end
end
