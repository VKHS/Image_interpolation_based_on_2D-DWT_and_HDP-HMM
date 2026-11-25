function test_resize_golden()
%TEST_RESIZE_GOLDEN imresize matrices and LR generation match Python.
g = golden_path('golden_resize');
dh_assert_close(dh_resize_matrix(16, 8, 0.5, 'bicubic', true), g.Wd, 1e-13, 'bicubic down');
dh_assert_close(dh_resize_matrix(8, 16, 2, 'bicubic', true), g.Wu_bicubic, 1e-13, 'bicubic up');
dh_assert_close(dh_resize_matrix(8, 16, 2, 'nearest', true), g.Wu_nearest, 1e-13, 'nearest up');
dh_assert_close(dh_resize_matrix(8, 16, 2, 'bilinear', true), g.Wu_bilinear, 1e-13, 'bilinear up');
dh_assert_close(dh_resize_matrix(8, 16, 2, 'lanczos3', true), g.Wu_lanczos3, 1e-13, 'lanczos3 up');
dh_assert_close(dh_image_utils('degrade', g.hr, 'bicubic'), g.lr_bicubic, 0, 'LR bicubic');
dh_assert_close(dh_image_utils('degrade', g.hr, 'average'), g.lr_average, 0, 'LR average');
dh_assert_close(dh_image_utils('degrade', g.hr, 'bicubic', false), g.lr_bicubic_noq, 1e-11, 'LR bicubic float');
end
