function test_hdphmm_golden()
%TEST_HDPHMM_GOLDEN Blocked Gibbs sweeps reproduce the Python sample path exactly.
g = golden_path('golden_hdphmm');
fields = {'beta', 'pi0', 'Pi', 'mu', 'sig2', 'ra', 'rs2', 'alpha', 'gamma'};

% --- independent chains, Gaussian emissions (FFBS)
m = DhHdpHmm(g.cfg, DhRng(77));
z0 = dh_two_state_assignment(g.Y, 0.5);
dh_assert_close(z0, g.z0, 0, 'two-state start');
m.init_params_from_assignment(g.Y, z0);
compare(m.st, g, 'init_', 1e-12);
for it = 1:3
    z = m.sweep(g.Y);
    dh_assert_close(z, g.(sprintf('z%d', it)), 0, sprintf('states after sweep %d', it));
    compare(m.st, g, sprintf('s%d_', it), 1e-9);
end

% --- leaf regression emission at the last node
ml = DhHdpHmm(g.cfgl, DhRng(78));
zl = dh_two_state_assignment(g.Yl(:, 1:3), 0.5);
zl = [zl, zl(:, 3)];
dh_assert_close(zl, g.zl0, 0, 'leaf two-state start');
ml.init_params_from_assignment(g.Yl, zl, g.W, g.Tt);
compare(ml.st, g, 'linit_', 1e-12);
for it = 1:2
    z = ml.sweep(g.Yl, g.W, g.Tt);
    dh_assert_close(z, g.(sprintf('lz%d', it)), 0, sprintf('leaf states after sweep %d', it));
    compare(ml.st, g, sprintf('l%d_', it), 1e-9);
end

% --- one shared chain, collapsed node blocks (filter-learning sampler)
ms = DhHdpHmm(g.cfgs, DhRng(79));
seed = dh_two_state_assignment(g.Ys(1, :), 0.5);
dh_assert_close(seed, g.sinit_path, 0, 'shared seed');
ms.init_params_from_assignment(g.Ys(1, :), seed);
compare(ms.st, g, 'sinit_', 1e-12);
path = seed;
for it = 1:3
    path = ms.sweep_shared_collapsed(g.Ys, path);
    dh_assert_close(path, g.(sprintf('spath%d', it)), 0, sprintf('shared path after sweep %d', it));
    compare(ms.st, g, sprintf('ss%d_', it), 1e-9);
end

% --- Chinese-restaurant seating (Eq. (7)-(10)) and CRT tables
mc = DhHdpHmm(g.cfgs, DhRng(80));
mc.init_params_from_assignment(g.Ys(1, :), seed);
dh_assert_close(mc.crp_seat(g.Ys(2, :), g.Ys(1, :), seed), g.crp, 0, 'CRP seating');
mt = DhHdpHmm(dh_hdphmm_config('K', 4), DhRng(81));
dh_assert_close(mt.sample_tables(g.n0, g.nn), g.tables, 0, 'CRT tables');

    function compare(st, gg, prefix, tol)
        for f = 1:numel(fields)
            dh_assert_close(st.(fields{f}), gg.([prefix fields{f}]), tol, [prefix fields{f}]);
        end
    end
end
