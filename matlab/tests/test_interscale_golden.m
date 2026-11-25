function test_interscale_golden()
%TEST_INTERSCALE_GOLDEN Inter-scale HDP-HMM training and detail prediction match Python.
g = golden_path('golden_interscale');
pairs = {{g.X1, g.Y1}, {g.X2, g.Y2}, {g.X3, g.Y3}};
cfg = dh_interscale_config('sweeps', g.sweeps, 'burn_in', g.burn_in, 'thin', g.thin, ...
                           'max_chains_per_pair', g.max_chains);
cfg.hdp.K = g.icfg_K;
ism = dh_train_interscale(pairs, g.h, cfg, DhRng(2023));
names = {'LH', 'HL', 'HH'};
for o = 1:3
    n = names{o};
    om = ism.(n);
    dh_assert_close(om.mean, g.([n '_mean']), 1e-12, [n ' mean']);
    dh_assert_close(om.std, g.([n '_std']), 1e-12, [n ' std']);
    dh_assert_close(om.constant_gain, g.([n '_cg']), 1e-10, [n ' constant gain']);
    assert(numel(om.samples) == g.([n '_ns']), 'number of kept samples');
    dh_assert_close(om.final_z, g.([n '_z']), 0, [n ' final states']);
    ra = cell2mat(cellfun(@(s) s.ra, om.samples', 'UniformOutput', false));
    mu = cell2mat(cellfun(@(s) s.mu, om.samples', 'UniformOutput', false));
    dh_assert_close(ra, g.([n '_ra']), 1e-8, [n ' gains']);
    dh_assert_close(mu, g.([n '_mu']), 1e-8, [n ' emission means']);
    Pi = g.([n '_Pi']);
    for i = 1:numel(om.samples)
        dh_assert_close(om.samples{i}.Pi, squeeze(Pi(i, :, :)), 1e-8, [n ' transitions']);
    end
end
dec = dh_wavedec2(g.X3, g.h, 3);
dh_assert_close(dh_chain_observations(dec, 1), g.obs_LH, 1e-12, 'chain observations');
[bands, gains] = dh_predict_details(g.X3, g.h, ism);
dh_assert_close(bands{1}, g.bLH, 1e-8, 'LH0');
dh_assert_close(bands{2}, g.bHL, 1e-8, 'HL0');
dh_assert_close(bands{3}, g.bHH, 1e-8, 'HH0');
dh_assert_close(gains{1}, g.gLH, 1e-8, 'LH gain map');
end
