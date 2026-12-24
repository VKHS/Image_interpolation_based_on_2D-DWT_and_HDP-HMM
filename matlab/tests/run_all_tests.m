function ok = run_all_tests()
%RUN_ALL_TESTS Run the MATLAB test suite (golden-vector parity with Python + properties + smoke).
%   >> cd matlab; setup_paths; run_all_tests
%   Each golden test compares the MATLAB implementation with vectors written by
%   python/scripts/make_golden.py.  Because both languages share the portable
%   random number generator, the Gibbs sampler tests compare sweep by sweep.
tests = {@test_rng_golden, @test_filters_golden, @test_dwt_golden, @test_resize_golden, ...
         @test_transband_golden, @test_metrics_golden, @test_hdphmm_golden, ...
         @test_filter_learning_golden, @test_interscale_golden, @test_inference_golden, ...
         @test_stochastic_golden, @test_properties, @test_pipeline_golden, @smoke_test};
n_pass = 0;
fails = {};
for i = 1:numel(tests)
    name = func2str(tests{i});
    t0 = tic;
    try
        tests{i}();
        n_pass = n_pass + 1;
        fprintf('PASS  %-30s (%.1f s)\n', name, toc(t0));
    catch err
        fails{end + 1} = sprintf('%s: %s', name, err.message); %#ok<AGROW>
        fprintf('FAIL  %-30s %s\n', name, err.message);
    end
end
fprintf('\n%d / %d test groups passed\n', n_pass, numel(tests));
for i = 1:numel(fails)
    fprintf('  - %s\n', fails{i});
end
ok = isempty(fails);
end
