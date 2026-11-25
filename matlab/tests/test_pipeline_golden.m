function test_pipeline_golden()
%TEST_PIPELINE_GOLDEN Gallery, end-to-end training and interpolation match Python.
g = golden_path('golden_pipeline');
[pairs, info] = dh_datasets('gallery', {'camera', 'brick'}, 3, 64, 3);
dh_assert_close(info(:, 2), g.gallery_r0, 0, 'gallery rows');
dh_assert_close(info(:, 3), g.gallery_c0, 0, 'gallery columns');
dh_assert_close(pairs{1}{2}, g.hr0, 0, 'first HR patch');
model = dh_train(pairs, dh_config('fast'));
dh_assert_close(model.c, g.c, 1e-7, 'learned half filter');
lr = dh_image_utils('degrade', pairs{1}{2});
dh_assert_close(lr, g.lr, 0, 'LR patch');
dh_assert_close(dh_interpolate(model, lr), g.out, 1e-6, 'interpolated patch');
end
